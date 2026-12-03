#!/usr/bin/env python3
"""
Standalone CPU-Only (Zero-GPU) Omni Multimodal Runtime for LiquidAI LFM3-Omni-2B & d1-Omni-2B.
Zero trust_remote_code / zero transformers version drift / strict=True safetensors loading!

Supports:
  - Vision Input  : Lfm3VlVisionModel (14L, H=1024) + Lfm3OmniMultiModalProjector (379 MB BF16)
  - Video Input   : PyAV / ffmpeg frame decoding + temporal_patch_size=2 patchification + timestamps
  - Audio Input   : PyAV / ffmpeg 16 kHz mono decode + 128-bin Slaney log-mel + Lfm3OmniEncoder (17L) + Lfm3OmniProjector (230 MB BF16)
  - Audio Output  : Lfm3OmniCodebookEmbedding + Lfm3OmniDepthDecoder (3L MaskGIT [4,4,4]) + LiquidCodecDecoder (24 kHz WAV, 414 MB BF16)
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import subprocess
import tempfile
import time
import urllib.request
import wave
from collections import OrderedDict
from typing import Any

# Hard zero-GPU guard BEFORE importing torch
os.environ.setdefault("ROCR_VISIBLE_DEVICES", "")
os.environ.setdefault("HIP_VISIBLE_DEVICES", "")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open


# ---------------------------------------------------------------------------
# Pure-NumPy Slaney Mel Filterbank (exact match to transformers.audio_utils)
# ---------------------------------------------------------------------------
def _hertz_to_mel_slaney(freq: np.ndarray | float) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    f = np.asarray(freq, dtype=np.float64)
    mels = 3.0 * f / 200.0
    return np.where(f >= min_log_hertz, min_log_mel + np.log(np.maximum(f, min_log_hertz) / min_log_hertz) * logstep, mels)


def _mel_to_hertz_slaney(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    m = np.asarray(mels, dtype=np.float64)
    freqs = 200.0 * m / 3.0
    return np.where(m >= min_log_mel, min_log_hertz * np.exp(logstep * (m - min_log_mel)), freqs)


def build_slaney_mel_filters(
    num_frequency_bins: int = 201,
    num_mel_filters: int = 128,
    min_frequency: float = 0.0,
    max_frequency: float = 8000.0,
    sampling_rate: int = 16000,
) -> np.ndarray:
    mel_min = float(_hertz_to_mel_slaney(min_frequency))
    mel_max = float(_hertz_to_mel_slaney(max_frequency))
    mel_freqs = np.linspace(mel_min, mel_max, num_mel_filters + 2)
    filter_freqs = _mel_to_hertz_slaney(mel_freqs)
    fft_freqs = np.linspace(0.0, sampling_rate / 2.0, num_frequency_bins)
    filter_diff = np.diff(filter_freqs)
    slopes = np.expand_dims(filter_freqs, 0) - np.expand_dims(fft_freqs, 1)
    down_slopes = -slopes[:, :-2] / filter_diff[:-1]
    up_slopes = slopes[:, 2:] / filter_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes))
    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    fb *= np.expand_dims(enorm, 0)
    return fb.astype(np.float32)


# ---------------------------------------------------------------------------
# Shared Primitive Layers
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, scale_in_fp32: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.scale_in_fp32 = scale_in_fp32

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.scale_in_fp32:
            return (xf * self.weight.float()).to(dt)
        return self.weight * xf.to(dt)


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w3 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, nkv, s, d = x.shape
    return x[:, :, None, :, :].expand(b, nkv, n_rep, s, d).reshape(b, nkv * n_rep, s, d)


def compute_1d_rope(seq_len: int, head_dim: int, theta: float = 1_000_000.0) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


# ---------------------------------------------------------------------------
# 1. Vision Tower (Lfm3VlVisionModel + Lfm3OmniMultiModalProjector)
# ---------------------------------------------------------------------------
class VisionAttention(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.num_heads = cfg["num_attention_heads"]
        self.num_kv_heads = cfg["num_key_value_heads"]
        self.n_rep = self.num_heads // self.num_kv_heads
        self.head_dim = cfg["hidden_size"] // self.num_heads
        self.q_proj = nn.Linear(cfg["hidden_size"], self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg["hidden_size"], self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg["hidden_size"], self.num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(self.num_heads * self.head_dim, cfg["hidden_size"], bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, eps=cfg["norm_eps"])
        self.k_layernorm = RMSNorm(self.head_dim, eps=cfg["norm_eps"])

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, frame_shapes: list[list[int]]) -> torch.Tensor:
        n = x.shape[0]
        q = self.q_layernorm(self.q_proj(x).view(n, self.num_heads, self.head_dim))
        k = self.k_layernorm(self.k_proj(x).view(n, self.num_kv_heads, self.head_dim))
        v = self.v_proj(x).view(n, self.num_kv_heads, self.head_dim)

        dt = q.dtype
        c = cos.unsqueeze(-2)
        s = sin.unsqueeze(-2)
        q = (q.float() * c + rotate_half(q.float()) * s).to(dt)
        k = (k.float() * c + rotate_half(k.float()) * s).to(dt)

        q = q.transpose(0, 1).unsqueeze(0)  # [1, H, N, D]
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        lengths = [h * w for h, w in frame_shapes]

        if len(set(lengths)) == 1:
            nf = len(lengths)
            L = lengths[0]
            qb = q.reshape(self.num_heads, nf, L, self.head_dim).transpose(0, 1)
            kb = repeat_kv(k.reshape(self.num_kv_heads, nf, L, self.head_dim).transpose(0, 1), self.n_rep)
            vb = repeat_kv(v.reshape(self.num_kv_heads, nf, L, self.head_dim).transpose(0, 1), self.n_rep)
            out = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False)
            out = out.transpose(1, 2).reshape(n, -1)
        else:
            outs = []
            off = 0
            for L in lengths:
                qf = q[:, :, off : off + L, :]
                kf = repeat_kv(k[:, :, off : off + L, :], self.n_rep)
                vf = repeat_kv(v[:, :, off : off + L, :], self.n_rep)
                of = F.scaled_dot_product_attention(qf, kf, vf, is_causal=False)
                outs.append(of.transpose(1, 2).reshape(L, -1))
                off += L
            out = torch.cat(outs, dim=0)
        return self.out_proj(out)


class VisionConv2d(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.spatial_merge_size = cfg["spatial_merge_size"]
        h = cfg["hidden_size"]
        ks = cfg["conv_kernel_size"]
        self.in_proj = nn.Linear(h, 3 * h, bias=False)
        self.spatial_conv = nn.Conv2d(h, h, kernel_size=ks, padding=ks // 2, groups=h, bias=False)
        self.out_proj = nn.Linear(h, h, bias=False)

    def forward(self, x: torch.Tensor, frame_shapes: list[list[int]]) -> torch.Tensor:
        B, C, xv = self.in_proj(x).chunk(3, dim=-1)
        gated = B * xv
        m = self.spatial_merge_size
        if len(set(map(tuple, frame_shapes))) == 1:
            nf = len(frame_shapes)
            hh, ww = frame_shapes[0]
            fr = gated.view(nf, hh // m, ww // m, m, m, -1).permute(0, 5, 1, 3, 2, 4).reshape(nf, -1, hh, ww)
            fr = self.spatial_conv(fr)
            co = fr.view(nf, -1, hh // m, m, ww // m, m).permute(0, 2, 4, 3, 5, 1).reshape(gated.shape[0], -1)
        else:
            outs = []
            lengths = [hh * ww for hh, ww in frame_shapes]
            for fr, (hh, ww) in zip(torch.split(gated, lengths, dim=0), frame_shapes):
                fr = fr.view(hh // m, ww // m, m, m, -1).permute(4, 0, 2, 1, 3).reshape(1, -1, hh, ww)
                fr = self.spatial_conv(fr)
                outs.append(fr.view(-1, hh // m, m, ww // m, m).permute(1, 3, 2, 4, 0).reshape(hh * ww, -1))
            co = torch.cat(outs, dim=0)
        return self.out_proj(C * co)


class VisionLayer(nn.Module):
    def __init__(self, cfg: dict, layer_idx: int):
        super().__init__()
        self.is_attn = cfg["layer_types"][layer_idx] == "full_attention"
        if self.is_attn:
            self.self_attn = VisionAttention(cfg)
        else:
            self.conv = VisionConv2d(cfg)
        self.feed_forward = SwiGLUMLP(cfg["hidden_size"], cfg["intermediate_size"])
        self.operator_norm = RMSNorm(cfg["hidden_size"], eps=cfg["norm_eps"])
        self.ffn_norm = RMSNorm(cfg["hidden_size"], eps=cfg["norm_eps"])

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, frame_shapes: list[list[int]]) -> torch.Tensor:
        if self.is_attn:
            x = x + self.self_attn(self.operator_norm(x), cos, sin, frame_shapes)
        else:
            x = x + self.conv(self.operator_norm(x), frame_shapes)
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class OmniVisionTower(nn.Module):
    def __init__(self, vcfg: dict):
        super().__init__()
        self.vcfg = vcfg
        self.spatial_merge_size = vcfg["spatial_merge_size"]
        patch_dim = vcfg["in_channels"] * vcfg["temporal_patch_size"] * (vcfg["patch_size"] ** 2)
        self.patchifier = nn.Linear(patch_dim, vcfg["hidden_size"], bias=False)
        self.embedding_norm = RMSNorm(vcfg["hidden_size"], eps=vcfg["norm_eps"])
        self.layers = nn.ModuleList([VisionLayer(vcfg, i) for i in range(vcfg["num_hidden_layers"])])

        base = vcfg["rope_parameters"]["rope_theta"]
        spatial_dim = vcfg["hidden_size"] // vcfg["num_attention_heads"] // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32) / spatial_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _compute_axial_rope(self, grid_thw: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.spatial_merge_size
        pos_list = []
        for t, h, w in grid_thw:
            hp = torch.arange(h).unsqueeze(1).expand(-1, w).reshape(h // m, m, w // m, m).transpose(1, 2).flatten()
            wp = torch.arange(w).unsqueeze(0).expand(h, -1).reshape(h // m, m, w // m, m).transpose(1, 2).flatten()
            pos_list.append(torch.stack([hp, wp], dim=-1).repeat(t, 1))
        pos_ids = torch.cat(pos_list, dim=0).float()  # (N, 2)
        freqs = pos_ids[..., None] * self.inv_freq  # (N, 2, D/4)
        cos = freqs.cos()
        sin = freqs.sin()
        cos_hw = torch.cat([cos[:, 0], cos[:, 1]], dim=-1)
        sin_hw = torch.cat([sin[:, 0], sin[:, 1]], dim=-1)
        return torch.cat([cos_hw, cos_hw], dim=-1), torch.cat([sin_hw, sin_hw], dim=-1)

    def forward(self, pixel_values: torch.Tensor, grid_thw: list[list[int]]) -> torch.Tensor:
        cos, sin = self._compute_axial_rope(grid_thw)
        frame_shapes = []
        for t, h, w in grid_thw:
            for _ in range(t):
                frame_shapes.append([h, w])
        x = self.embedding_norm(self.patchifier(pixel_values.to(self.patchifier.weight.dtype)))
        for layer in self.layers:
            x = layer(x, cos, sin, frame_shapes)
        return x


class OmniMultiModalProjector(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        vh = cfg["vision_config"]["hidden_size"]
        df = cfg["downsample_factor"]
        ph = cfg["projector_hidden_size"]
        th = cfg["text_config"]["hidden_size"]
        bias = cfg.get("projector_bias", True)
        self.layer_norm = nn.LayerNorm(vh, eps=cfg.get("projector_layer_norm_eps", 1e-6))
        self.linear_1 = nn.Linear(vh * df * df, ph, bias=bias)
        self.linear_2 = nn.Linear(ph, th, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x).reshape(-1, self.linear_1.in_features)
        return self.linear_2(F.gelu(self.linear_1(x)))


# ---------------------------------------------------------------------------
# 2. Generic LFM2 / LFM3 Sequence Stack (used by AudioEncoder, DepthDecoder, LiquidCodecDecoder!)
# ---------------------------------------------------------------------------
class LfmShortConv1d(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.in_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.conv = nn.Conv1d(hidden_size, hidden_size, kernel_size=kernel_size, groups=hidden_size, bias=False, padding=kernel_size - 1)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, H]
        seq_len = x.shape[1]
        bcx = self.in_proj(x).transpose(1, 2)  # [B, 3H, T]
        B, C, xv = bcx.chunk(3, dim=1)
        y = self.conv(B * xv)[:, :, :seq_len]
        return self.out_proj((C * y).transpose(1, 2))


class LfmSelfAttn(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
        is_lfm3: bool,
        is_causal: bool,
        sliding_window: int | None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.n_rep = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.is_lfm3 = is_lfm3
        self.is_causal = is_causal
        self.sliding_window = sliding_window

        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        if is_lfm3:
            self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
            self.q_norm = RMSNorm(head_dim, eps=eps)
            self.k_norm = RMSNorm(head_dim, eps=eps)
            self.gate_proj = nn.Linear(hidden_size, num_heads, bias=False)
        else:
            self.out_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
            self.q_layernorm = RMSNorm(head_dim, eps=eps)
            self.k_layernorm = RMSNorm(head_dim, eps=eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim)

        if self.is_lfm3:
            q = self.q_norm(q)
            k = self.k_norm(k)
        else:
            q = self.q_layernorm(q)
            k = self.k_layernorm(k)

        dt = q.dtype
        c = cos[:T].unsqueeze(0).unsqueeze(2)  # [1, T, 1, D]
        s = sin[:T].unsqueeze(0).unsqueeze(2)
        q = (q.float() * c + rotate_half(q.float()) * s).to(dt)
        k = (k.float() * c + rotate_half(k.float()) * s).to(dt)

        q = q.transpose(1, 2)  # [B, H, T, D]
        k = repeat_kv(k.transpose(1, 2), self.n_rep)
        v = repeat_kv(v.transpose(1, 2), self.n_rep)

        if attn_mask is not None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)
        out = out.transpose(1, 2)  # [B, T, H, D]
        if self.is_lfm3:
            gate = torch.sigmoid(self.gate_proj(x)).unsqueeze(-1)
            out = (out * gate).reshape(B, T, -1)
            return self.o_proj(out)
        return self.out_proj(out.reshape(B, T, -1))


class LfmBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        layer_type: str,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        conv_k: int,
        eps: float,
        is_lfm3: bool,
        use_sandwich: bool,
        is_causal: bool,
        sliding_window: int | None,
    ):
        super().__init__()
        self.is_attn = layer_type != "conv"
        self.use_sandwich = use_sandwich
        if self.is_attn:
            self.self_attn = LfmSelfAttn(
                hidden_size, num_heads, num_kv_heads, head_dim, eps, is_lfm3, is_causal, sliding_window
            )
        else:
            self.conv = LfmShortConv1d(hidden_size, conv_k)
        self.feed_forward = SwiGLUMLP(hidden_size, intermediate_size)
        self.operator_norm = RMSNorm(hidden_size, eps=eps)
        self.ffn_norm = RMSNorm(hidden_size, eps=eps)
        if use_sandwich:
            self.post_operator_norm = RMSNorm(hidden_size, eps=eps)
            self.post_ffn_norm = RMSNorm(hidden_size, eps=eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        if self.is_attn:
            op = self.self_attn(self.operator_norm(x), cos, sin, attn_mask)
        else:
            op = self.conv(self.operator_norm(x))
        if self.use_sandwich:
            op = self.post_operator_norm(op)
        x = x + op
        ff = self.feed_forward(self.ffn_norm(x))
        if self.use_sandwich:
            ff = self.post_ffn_norm(ff)
        return x + ff


class LfmBackbone(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        layer_types: list[str],
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        conv_k: int,
        eps: float,
        rope_theta: float,
        is_lfm3: bool,
        use_sandwich: bool,
        is_causal: bool,
        sliding_window: int | None,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.is_causal = is_causal
        self.sliding_window = sliding_window
        self.layers = nn.ModuleList(
            [
                LfmBlock(
                    hidden_size,
                    intermediate_size,
                    lt,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    conv_k,
                    eps,
                    is_lfm3,
                    use_sandwich,
                    is_causal,
                    sliding_window,
                )
                for lt in layer_types
            ]
        )
        self.embedding_norm = RMSNorm(hidden_size, eps=eps)

    def _build_mask(self, T: int, dtype: torch.dtype) -> torch.Tensor | None:
        if not self.is_causal:
            return None
        if self.sliding_window is None or T <= 1:
            return None  # SDPA is_causal=True fast path
        i = torch.arange(T).unsqueeze(1)
        j = torch.arange(T).unsqueeze(0)
        allowed = (j <= i) & (j > i - self.sliding_window)
        mask = torch.zeros((1, 1, T, T), dtype=dtype)
        mask.masked_fill_(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.shape[1]
        cos, sin = compute_1d_rope(T, self.head_dim, self.rope_theta)
        mask = self._build_mask(T, x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        return self.embedding_norm(x)


# ---------------------------------------------------------------------------
# 3. Audio Input Encoder (Lfm3OmniEncoder + Lfm3OmniProjector)
# ---------------------------------------------------------------------------
class OmniAudioDownsampler(nn.Module):
    def __init__(self, acfg: dict):
        super().__init__()
        c = acfg["conv_channels"]
        kw = dict(kernel_size=3, stride=2, padding=1)
        self.conv_in = nn.Conv2d(1, c, **kw)
        self.conv_mid = nn.Conv2d(c, c, groups=c, **kw)
        self.lin_mid = nn.Conv2d(c, c, kernel_size=1)
        self.conv_end = nn.Conv2d(c, c, groups=c, **kw)
        self.lin_end = nn.Conv2d(c, c, kernel_size=1)
        self.lin_out = nn.Conv1d(acfg["num_mel_bins"] * c // 8, acfg["hidden_size"], kernel_size=1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        def mask_pad(h: torch.Tensor, ls: torch.Tensor | None) -> torch.Tensor:
            if ls is None:
                return h
            v = torch.arange(h.shape[-1])[None] < ls[:, None]
            return h * v[:, None, None].to(h.dtype)

        h = mask_pad(x.unsqueeze(1), lengths)
        h = F.silu(self.conv_in(h))
        ls = None if lengths is None else (lengths + 1) // 2
        h = mask_pad(h, ls)
        h = F.silu(self.lin_mid(self.conv_mid(h)))
        ls = None if ls is None else (ls + 1) // 2
        h = mask_pad(h, ls)
        h = F.silu(self.lin_end(self.conv_end(h)))
        return self.lin_out(h.flatten(1, 2))


class OmniAudioEncoder(nn.Module):
    def __init__(self, acfg: dict):
        super().__init__()
        self.acfg = acfg
        self.downsample = OmniAudioDownsampler(acfg)
        tc = acfg["text_config"]
        # LFM2 block_auto_adjust_ff_dim: 2/3 * intermediate_size rounded to block_multiple_of (256) -> 1792
        inter = tc["intermediate_size"]
        if tc.get("block_auto_adjust_ff_dim", False):
            mult = tc.get("block_multiple_of", 256)
            ff_m = tc.get("block_ffn_dim_multiplier", 1.0)
            inter = int(2 * inter / 3)
            inter = int(ff_m * inter)
            inter = mult * ((inter + mult - 1) // mult)
        self.lfm = LfmBackbone(
            hidden_size=tc["hidden_size"],
            intermediate_size=inter,
            layer_types=tc["layer_types"],
            num_heads=tc["num_attention_heads"],
            num_kv_heads=tc["num_key_value_heads"],
            head_dim=tc["hidden_size"] // tc["num_attention_heads"],
            conv_k=tc["conv_L_cache"],
            eps=tc["norm_eps"],
            rope_theta=tc["rope_parameters"]["rope_theta"],
            is_lfm3=False,
            use_sandwich=False,
            is_causal=True,
            sliding_window=acfg["sliding_window"],
        )

    def forward(self, input_features: torch.Tensor, feature_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.downsample(input_features.to(self.downsample.conv_in.weight.dtype), feature_lengths).transpose(1, 2)
        out = self.lfm(x)
        out_lens = -(feature_lengths // -8)
        return out, out_lens


class OmniAudioProjector(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        in_f = cfg["audio_encoder_config"]["hidden_size"]
        out_f = cfg["text_config"]["hidden_size"]
        self.layer_norm = nn.LayerNorm(in_f)
        self.linear_1 = nn.Linear(in_f, out_f)
        self.linear_2 = nn.Linear(out_f, out_f)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.gelu(self.linear_1(self.layer_norm(x))))


# ---------------------------------------------------------------------------
# 4. Audio Output Decoder (DepthDecoder + CodebookEmbedding + LiquidCodecDecoder)
# ---------------------------------------------------------------------------
class CodebookHead(nn.Module):
    def __init__(self, codebook_size: int, hidden_size: int, eps: float):
        super().__init__()
        self.embedding = nn.Embedding(codebook_size, hidden_size)
        self.embedding_norm = RMSNorm(hidden_size, eps=eps, scale_in_fp32=True)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        return self.embedding(codes)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(self.embedding_norm(h), self.embedding.weight)


class OmniDepthDecoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        dc = cfg["depth_config"]
        self.num_codebooks = cfg["num_codebooks"]
        self.codebook_size = cfg["codebook_size"]
        self.audio_eos_code = cfg["audio_eos_code"]
        self.maskgit_schedule = list(cfg.get("maskgit_schedule", [4, 4, 4]))
        self.hidden_size = dc["hidden_size"]
        self.depth_linear = nn.Linear(cfg["text_config"]["hidden_size"], self.num_codebooks * self.hidden_size)
        self.mask_embedding = nn.Parameter(torch.empty(self.hidden_size))
        self.model = LfmBackbone(
            hidden_size=dc["hidden_size"],
            intermediate_size=dc["intermediate_size"],
            layer_types=dc["layer_types"],
            num_heads=dc["num_attention_heads"],
            num_kv_heads=dc["num_key_value_heads"],
            head_dim=dc["head_dim"],
            conv_k=dc.get("conv_L_cache", 7),
            eps=dc["norm_eps"],
            rope_theta=dc["rope_parameters"]["full_attention"]["rope_theta"],
            is_lfm3=True,
            use_sandwich=False,
            is_causal=False,  # bidirectional across the 12 codebooks!
            sliding_window=None,
        )
        self.depth_embeddings = nn.ModuleList(
            [CodebookHead(self.codebook_size, self.hidden_size, dc["norm_eps"]) for _ in range(self.num_codebooks)]
        )

    def forward(self, hidden_states: torch.Tensor, codes: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
        depth_in = self.depth_linear(hidden_states.to(self.depth_linear.weight.dtype)).unflatten(-1, (self.num_codebooks, self.hidden_size))
        code_emb = torch.stack([emb(codes[..., i]) for i, emb in enumerate(self.depth_embeddings)], dim=-2)
        depth_in = depth_in + torch.where(masked[..., None], self.mask_embedding.to(code_emb.dtype), code_emb)
        depth_out = self.model(depth_in)
        return torch.stack([emb.logits(depth_out[:, i]) for i, emb in enumerate(self.depth_embeddings)], dim=1)

    @torch.inference_mode()
    def sample_frame(
        self,
        hidden_state: torch.Tensor,
        temperature: float = 0.4,
        top_k: int | None = None,
        repetition_penalty: float = 1.2,
        history: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if hidden_state.ndim == 1:
            hidden_state = hidden_state.unsqueeze(0)
        codes = torch.zeros((1, self.num_codebooks), dtype=torch.long)
        revealed = torch.zeros((1, self.num_codebooks), dtype=torch.bool)
        order = torch.randperm(self.num_codebooks)
        hist_t = torch.stack(history, dim=0) if history else None  # [T_prev, 12]

        offset = 0
        for count in self.maskgit_schedule:
            pick = order[offset : offset + count]
            offset += count
            logits = self.forward(hidden_state, codes, ~revealed)[0]  # [12, 2017]
            for idx in pick.tolist():
                sc = logits[idx].float().clone()
                if repetition_penalty and repetition_penalty != 1.0 and hist_t is not None:
                    prev = hist_t[:, idx].unique()
                    vals = sc[prev]
                    sc[prev] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
                if temperature is None or temperature <= 0:
                    tok = int(sc.argmax().item())
                else:
                    sc = sc / float(temperature)
                    if top_k is not None and top_k > 0 and top_k < sc.numel():
                        topv, _ = torch.topk(sc, int(top_k))
                        sc[sc < topv[-1]] = float("-inf")
                    probs = F.softmax(sc, dim=-1)
                    tok = int(torch.multinomial(probs, 1).item())
                codes[0, idx] = tok
            revealed[0, pick] = True
        return codes[0]


class LiquidCodecDecoderStandalone(nn.Module):
    def __init__(self, ccfg: dict):
        super().__init__()
        self.sample_rate = ccfg.get("sampling_rate", 24000)
        self.n_q = ccfg["n_q"]
        self.levels = list(ccfg["fsq_levels"])
        self.codebook_dim = len(self.levels)
        self.codebook_size = math.prod(self.levels)
        self.frame_stack = ccfg["stft_frame_stack"]
        self.n_fft = ccfg["stft_n_fft"]
        self.hop_length = ccfg["stft_hop_length"]
        self.win_length = ccfg["stft_win_length"]

        levels_t = torch.tensor(self.levels, dtype=torch.int32)
        basis_t = torch.tensor([math.prod(self.levels[:i]) for i in range(self.codebook_dim)], dtype=torch.int32)
        self.register_buffer("fsq_levels_t", levels_t, persistent=False)
        self.register_buffer("fsq_basis_t", basis_t, persistent=False)
        self.register_buffer("istft_window", torch.hann_window(self.win_length, dtype=torch.float32), persistent=True)

        eff_dim = self.codebook_dim * self.n_q
        qdim = ccfg["quantizer_dim"]
        edim = ccfg["encoder_dim"]
        self.quantizer_project_out = nn.Linear(eff_dim, qdim) if qdim != eff_dim else nn.Identity()
        self.from_quantizer = nn.Linear(qdim, edim)
        self.lfm = LfmBackbone(
            hidden_size=edim,
            intermediate_size=2304,
            layer_types=["sliding_attention" if i in (2, 4, 6) else "conv" for i in range(8)],
            num_heads=8,
            num_kv_heads=2,
            head_dim=64,
            conv_k=7,
            eps=1e-5,
            rope_theta=1_000_000.0,
            is_lfm3=True,
            use_sandwich=True,
            is_causal=True,
            sliding_window=ccfg.get("decoder_window", 30),
        )
        self.lin = nn.Linear(edim, 2 * (self.n_fft // 2 + 1))

    @torch.inference_mode()
    def decode_codes(self, codes: torch.Tensor) -> np.ndarray:
        """codes: [num_frames, 12] int64 in [0, 2016) -> float32 waveform at 24 kHz."""
        if codes.numel() == 0:
            return np.zeros((0,), dtype=np.float32)
        # Clamp safety against EOS code
        c = codes.clamp(0, self.codebook_size - 1).unsqueeze(0).transpose(1, 2)  # [1, 12, T]
        idx = c.transpose(1, 2).unsqueeze(-1)  # [1, T, 12, 1]
        half_w = self.fsq_levels_t // 2
        lat = ((idx // self.fsq_basis_t) % self.fsq_levels_t - half_w) / half_w  # float32
        lat = lat.reshape(1, -1, self.n_q * self.codebook_dim)
        if isinstance(self.quantizer_project_out, nn.Linear):
            lat = self.quantizer_project_out(lat.to(self.quantizer_project_out.weight.dtype))
        emb = self.from_quantizer(lat.to(self.from_quantizer.weight.dtype))  # [1, T, 512]
        up = F.interpolate(emb.mT, emb.shape[1] * self.frame_stack, mode="nearest-exact").mT
        h = self.lfm(up)
        log_mag, angle = torch.chunk(self.lin(h).mT.contiguous(), 2, dim=1)
        spec = torch.polar(log_mag.float().exp(), angle.float())  # [1, 641, T_stft]
        num_frames = spec.shape[-1]
        frames = torch.fft.irfft(spec, self.n_fft, dim=1, norm="backward") * self.istft_window[None, :, None]
        out_sz = (num_frames - 1) * self.hop_length + self.win_length
        fold_kw = dict(output_size=(1, out_sz), kernel_size=(1, self.win_length), stride=(1, self.hop_length))
        audio = F.fold(frames, **fold_kw)[:, 0, 0]
        env = F.fold(self.istft_window.square().expand(1, num_frames, -1).transpose(1, 2), **fold_kw)[0, 0, 0]
        trim = (self.win_length - self.hop_length) // 2
        wav = (audio[:, trim:-trim] / env[trim:-trim].clamp_min(1e-8))[0].float().numpy()
        return np.clip(wav, -1.0, 1.0)


def wav_bytes_from_float32(samples: np.ndarray, sample_rate: int = 24000) -> bytes:
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 5. Media Decoding & Preprocessing Helpers (Images, Videos, Audio)
# ---------------------------------------------------------------------------
def _fetch_bytes(src: str) -> bytes:
    if src.startswith("data:"):
        _, b64 = src.split(",", 1)
        return base64.b64decode(b64)
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"User-Agent": "xdna-engine/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read()
    if src.startswith("file://"):
        src = src[7:]
    if os.path.exists(src):
        with open(src, "rb") as f:
            return f.read()
    # Fallback: raw base64
    return base64.b64decode(src)


def smart_resize_image(h: int, w: int, factor: int = 32, min_pixels: int = 65536, max_pixels: int = 1048576) -> tuple[int, int]:
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return h_bar, w_bar


def smart_resize_video(
    num_frames: int, h: int, w: int, temporal_factor: int = 2, factor: int = 32,
    min_pixels: int = 4096, max_pixels: int = 25165824, cap_per_frame_tokens: int = 256,
) -> tuple[int, int]:
    if h < factor or w < factor:
        sc = max(factor / h, factor / w)
        h, w = int(h * sc), int(w * sc)
    frame_cap = cap_per_frame_tokens * factor * factor
    px_per_frame = max(min(frame_cap, max_pixels // max(1, num_frames)), int(min_pixels * 1.05))
    budget = px_per_frame * num_frames
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    t_bar = max(temporal_factor, round(num_frames / temporal_factor) * temporal_factor)
    if t_bar * h_bar * w_bar > budget:
        beta = math.sqrt((num_frames * h * w) / budget)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (num_frames * h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return h_bar, w_bar


def decode_audio_16k(raw_bytes: bytes, fmt_hint: str = "wav") -> np.ndarray:
    """Decode any audio container (wav/mp3/ogg/flac/m4a/webm) into 16 kHz mono float32 via ffmpeg."""
    # Fast pure-Python path for uncompressed 16 kHz mono WAV
    if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WAVE":
        try:
            with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                    raw = wf.readframes(wf.getnframes())
                    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        except Exception:
            pass
    # General ffmpeg path (resamples any codec/rate/channel count to 16 kHz mono f32le!)
    cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", "pipe:0",
           "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, input=raw_bytes, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg audio decode failed: {proc.stderr.decode(errors='ignore')[:300]}")
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def decode_video_frames(
    raw_bytes: bytes, fps: float = 2.0, min_frames: int = 4, max_frames: int = 32, extract_audio: bool = False
) -> tuple[list[Image.Image], list[int], float, np.ndarray | None]:
    """Decode video frames via PyAV (with fps sampling & timestamps) and optional 16 kHz soundtrack."""
    import av

    bio = io.BytesIO(raw_bytes)
    container = av.open(bio)
    vstream = container.streams.video[0]
    src_fps = float(vstream.average_rate or vstream.guessed_rate or 24.0)
    if not (math.isfinite(src_fps) and src_fps > 0):
        src_fps = 24.0

    all_frames = []
    for frame in container.decode(video=0):
        all_frames.append(frame.to_image().convert("RGB"))
    container.close()
    if not all_frames:
        raise ValueError("Video contained 0 frames")

    total = len(all_frames)
    target = int(total / src_fps * fps)
    target = min(max(target, min_frames), max_frames, total)
    indices = np.linspace(0, total - 1, target).round().astype(int).tolist()
    sampled = [all_frames[i] for i in indices]

    audio_wav = None
    if extract_audio:
        try:
            audio_wav = decode_audio_16k(raw_bytes)
            if audio_wav.size < 400:
                audio_wav = None
        except Exception:
            audio_wav = None
    return sampled, indices, src_fps, audio_wav


# ---------------------------------------------------------------------------
# 6. Unified OmniRuntime (Loads ONLY Non-LLM Modules from model.safetensors!)
# ---------------------------------------------------------------------------
class OmniRuntime:
    def __init__(self, hf_model_dir: str, num_threads: int = 16, max_image_pixels: int = 1048576, cache_size: int = 64):
        torch.set_num_threads(num_threads)
        self.hf_model_dir = hf_model_dir
        self.max_image_pixels = max_image_pixels
        self._emb_cache: OrderedDict[str, tuple[np.ndarray, dict[str, Any]]] = OrderedDict()
        self._cache_size = cache_size

        with open(os.path.join(hf_model_dir, "config.json")) as f:
            self.cfg = json.load(f)
        self.is_omni = "vision_config" in self.cfg and "audio_encoder_config" in self.cfg
        self.has_audio_out = False
        self.vision_tower: OmniVisionTower | None = None
        self.mm_projector: OmniMultiModalProjector | None = None
        self.audio_encoder: OmniAudioEncoder | None = None
        self.audio_projector: OmniAudioProjector | None = None
        self.codebook_embedding: nn.Embedding | None = None
        self.depth_decoder: OmniDepthDecoder | None = None
        self.audio_codec: LiquidCodecDecoderStandalone | None = None

        if not self.is_omni:
            return

        t0 = time.perf_counter()
        self.image_token_id = int(self.cfg["image_token_id"])
        self.video_token_id = int(self.cfg["video_token_id"])
        self.audio_token_id = int(self.cfg["audio_token_id"])
        self.audio_out_token_id = int(self.cfg["audio_out_token_id"])
        self.audio_start_token_id = int(self.cfg["audio_start_token_id"])
        self.mixed_start_token_id = int(self.cfg["mixed_start_token_id"])
        self.text_end_token_id = int(self.cfg["text_end_token_id"])
        self.num_codebooks = int(self.cfg["num_codebooks"])
        self.codebook_size = int(self.cfg["codebook_size"])
        self.audio_eos_code = int(self.cfg["audio_eos_code"])
        self.interleaved_n_text = int(self.cfg.get("interleaved_n_text", 6))
        self.interleaved_n_audio = int(self.cfg.get("interleaved_n_audio", 12))

        self.mel_filters = torch.from_numpy(build_slaney_mel_filters(201, 128, 0.0, 8000.0, 16000))
        self.hann_window = torch.hann_window(400, dtype=torch.float32)

        self.vision_tower = OmniVisionTower(self.cfg["vision_config"]).to(torch.bfloat16).eval()
        self.mm_projector = OmniMultiModalProjector(self.cfg).to(torch.bfloat16).eval()
        self.audio_encoder = OmniAudioEncoder(self.cfg["audio_encoder_config"]).to(torch.bfloat16).eval()
        self.audio_projector = OmniAudioProjector(self.cfg).to(torch.bfloat16).eval()

        codec_dir = os.path.join(hf_model_dir, "audio_tokenizer")
        load_audio_out = os.path.exists(os.path.join(codec_dir, "model.safetensors"))
        if load_audio_out:
            self.codebook_embedding = nn.Embedding(
                self.num_codebooks * self.codebook_size, self.cfg["text_config"]["hidden_size"]
            ).to(torch.bfloat16).eval()
            self.depth_decoder = OmniDepthDecoder(self.cfg).to(torch.bfloat16).eval()

        mm_path = os.path.join(hf_model_dir, "omni_mm.safetensors")
        st_path = mm_path if os.path.exists(mm_path) else os.path.join(hf_model_dir, "model.safetensors")
        sd_v, sd_vp, sd_a, sd_ap, sd_cb, sd_dd = {}, {}, {}, {}, {}, {}
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith("model.vision_tower."):
                    sd_v[k[len("model.vision_tower."):]] = f.get_tensor(k)
                elif k.startswith("model.multi_modal_projector."):
                    sd_vp[k[len("model.multi_modal_projector."):]] = f.get_tensor(k)
                elif k.startswith("model.audio_encoder."):
                    sd_a[k[len("model.audio_encoder."):]] = f.get_tensor(k)
                elif k.startswith("model.audio_projector."):
                    sd_ap[k[len("model.audio_projector."):]] = f.get_tensor(k)
                elif load_audio_out and k.startswith("model.codebook_embedding."):
                    sd_cb[k[len("model.codebook_embedding."):]] = f.get_tensor(k)
                elif load_audio_out and k.startswith("model.depth_decoder."):
                    sd_dd[k[len("model.depth_decoder."):]] = f.get_tensor(k)

        self.vision_tower.load_state_dict(sd_v, strict=True)
        self.mm_projector.load_state_dict(sd_vp, strict=True)
        self.audio_encoder.load_state_dict(sd_a, strict=True)
        self.audio_projector.load_state_dict(sd_ap, strict=True)

        if load_audio_out and sd_cb and sd_dd:
            self.codebook_embedding.load_state_dict(sd_cb, strict=True)
            self.depth_decoder.load_state_dict(sd_dd, strict=True)
            with open(os.path.join(codec_dir, "config.json")) as f:
                ccfg = json.load(f)
            self.audio_codec = LiquidCodecDecoderStandalone(ccfg).to(torch.bfloat16).eval()
            self.audio_codec.istft_window = self.audio_codec.istft_window.float()
            sd_dec = {}
            with safe_open(os.path.join(codec_dir, "model.safetensors"), framework="pt", device="cpu") as cf:
                for k in cf.keys():
                    if k.startswith("decoder.lfm."):
                        sd_dec["lfm." + k[len("decoder.lfm."):]] = cf.get_tensor(k)
                    elif k.startswith("decoder.lin."):
                        sd_dec["lin." + k[len("decoder.lin."):]] = cf.get_tensor(k)
                    elif k == "decoder.istft.window":
                        sd_dec["istft_window"] = cf.get_tensor(k).float()
                    elif k.startswith("from_quantizer."):
                        sd_dec[k] = cf.get_tensor(k)
                    elif k.startswith("quantizer.project_out."):
                        sd_dec["quantizer_project_out." + k[len("quantizer.project_out."):]] = cf.get_tensor(k)
                    elif k.startswith("quantizer.fsq.project_out."):
                        sd_dec["quantizer_project_out." + k[len("quantizer.fsq.project_out."):]] = cf.get_tensor(k)
            self.audio_codec.load_state_dict(sd_dec, strict=True)
            self.has_audio_out = True

        dt = time.perf_counter() - t0
        print(
            f"[OMNI] Loaded CPU-only multimodal runtime from {hf_model_dir} in {dt:.2f}s "
            f"(vision=OK, audio_in=OK, audio_out={self.has_audio_out})",
            flush=True,
        )

    def _cache_get(self, key: str):
        if key in self._emb_cache:
            self._emb_cache.move_to_end(key)
            return self._emb_cache[key]
        return None

    def _cache_put(self, key: str, emb: np.ndarray, meta: dict[str, Any]):
        self._emb_cache[key] = (emb, meta)
        self._emb_cache.move_to_end(key)
        while len(self._emb_cache) > self._cache_size:
            self._emb_cache.popitem(last=False)

    @torch.inference_mode()
    def encode_image(self, image_source: str | bytes | Image.Image) -> tuple[np.ndarray, str]:
        """Returns (embeddings [N_tok, 2048] float32, media_sha256)."""
        if not self.is_omni:
            raise ValueError("Loaded model does not support image input")
        if isinstance(image_source, Image.Image):
            buf = io.BytesIO()
            image_source.convert("RGB").save(buf, format="PNG")
            raw = buf.getvalue()
            img = image_source.convert("RGB")
        elif isinstance(image_source, bytes):
            raw = image_source
            img = Image.open(io.BytesIO(raw)).convert("RGB")
        else:
            raw = _fetch_bytes(image_source)
            img = Image.open(io.BytesIO(raw)).convert("RGB")

        sha = hashlib.sha256(b"img:" + raw).hexdigest()[:24]
        hit = self._cache_get(sha)
        if hit is not None:
            return hit[0], sha

        w, h = img.size
        rh, rw = smart_resize_image(h, w, factor=32, min_pixels=65536, max_pixels=self.max_image_pixels)
        if (rw, rh) != (w, h):
            img = img.resize((rw, rh), Image.Resampling.BICUBIC)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - 0.5) / 0.5  # [H, W, 3]
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        gh, gw = rh // 16, rw // 16
        patches = t.reshape(1, 3, gh // 2, 2, 16, gw // 2, 2, 16).permute(0, 2, 5, 3, 6, 1, 4, 7)
        patches = patches.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, 2, -1, -1).reshape(gh * gw, 3 * 2 * 16 * 16)
        v_hid = self.vision_tower(patches, [[1, gh, gw]])
        emb = self.mm_projector(v_hid).float().numpy()  # [(gh//2)*(gw//2), 2048]
        self._cache_put(sha, emb, {"grid": [1, gh, gw]})
        return emb, sha

    @torch.inference_mode()
    def encode_video(
        self, video_source: str | bytes, fps: float = 2.0, max_frames: int = 16, use_audio: bool = False
    ) -> tuple[np.ndarray, list[float], int, np.ndarray | None, str]:
        """
        Returns:
          (vis_emb [grid_t * patch_tokens, 2048] float32,
           timestamps list[float] of len grid_t,
           patch_tokens_per_group int,
           optional audio_emb [N_aud, 2048] float32,
           media_sha256)
        """
        if not self.is_omni:
            raise ValueError("Loaded model does not support video input")
        raw = video_source if isinstance(video_source, bytes) else _fetch_bytes(video_source)
        sha = hashlib.sha256(f"vid:{fps}:{max_frames}:{use_audio}:".encode() + raw).hexdigest()[:24]
        hit = self._cache_get(sha)
        if hit is not None:
            meta = hit[1]
            return hit[0], meta["timestamps"], meta["patch_tokens"], meta["audio_emb"], sha

        frames, indices, src_fps, audio_wav = decode_video_frames(
            raw, fps=fps, min_frames=4, max_frames=max_frames, extract_audio=use_audio
        )
        # Ensure divisible by temporal_patch_size = 2
        if len(frames) % 2 == 1:
            frames.append(frames[-1])
            indices.append(indices[-1])
        nf = len(frames)
        w0, h0 = frames[0].size
        rh, rw = smart_resize_video(nf, h0, w0, temporal_factor=2, factor=32, cap_per_frame_tokens=192)
        arrs = []
        for fr in frames:
            if fr.size != (rw, rh):
                fr = fr.resize((rw, rh), Image.Resampling.BICUBIC)
            arrs.append((np.asarray(fr, dtype=np.float32) / 255.0 - 0.5) / 0.5)
        vid_t = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).unsqueeze(0)  # [1, T, 3, H, W]
        gt, gh, gw = nf // 2, rh // 16, rw // 16
        patches = vid_t.view(1, gt, 2, 3, gh // 2, 2, 16, gw // 2, 2, 16)
        patches = patches.permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9).reshape(gt * gh * gw, 3 * 2 * 16 * 16)
        v_hid = self.vision_tower(patches, [[gt, gh, gw]])
        vis_emb = self.mm_projector(v_hid).float().numpy()
        patch_tokens = (gh // 2) * (gw // 2)
        timestamps = [(indices[i] + indices[i + 1]) / (2.0 * src_fps) for i in range(0, nf, 2)]

        aud_emb = None
        if use_audio and audio_wav is not None and audio_wav.size > 0:
            aud_emb, _ = self.encode_audio_waveform(audio_wav, sha_tag=sha + "_aud")

        self._cache_put(sha, vis_emb, {"timestamps": timestamps, "patch_tokens": patch_tokens, "audio_emb": aud_emb})
        return vis_emb, timestamps, patch_tokens, aud_emb, sha

    @torch.inference_mode()
    def encode_audio_waveform(self, waveform: np.ndarray, sha_tag: str | None = None) -> tuple[np.ndarray, str]:
        if not self.is_omni:
            raise ValueError("Loaded model does not support audio input")
        wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
        sha = sha_tag or hashlib.sha256(b"aud:" + wav.tobytes()).hexdigest()[:24]
        hit = self._cache_get(sha)
        if hit is not None:
            return hit[0], sha

        n = wav.shape[0]
        pad_n = 400 if n < 400 else (n + (-(n - 400) % 160))
        wt = torch.from_numpy(wav)
        if pad_n > n:
            wt = F.pad(wt, (0, pad_n - n))
        spec = torch.stft(wt, n_fft=400, hop_length=160, win_length=400, window=self.hann_window, center=False, return_complex=True)
        power = spec.abs().square()
        log_mel = (self.mel_filters.T @ power).log10().clamp(min=-12.0)
        feat = ((log_mel + 4.0) / 4.0).unsqueeze(0)  # [1, 128, n_frames]
        flen = torch.tensor([feat.shape[-1]], dtype=torch.long)
        enc, enc_l = self.audio_encoder(feat, flen)
        emb = self.audio_projector(enc[0, : int(enc_l[0])]).float().numpy()  # [N_aud, 2048]
        self._cache_put(sha, emb, {"n_frames": int(feat.shape[-1])})
        return emb, sha

    @torch.inference_mode()
    def encode_audio(self, audio_source: str | bytes, fmt_hint: str = "wav") -> tuple[np.ndarray, str]:
        raw = audio_source if isinstance(audio_source, bytes) else _fetch_bytes(audio_source)
        sha = hashlib.sha256(b"audb:" + raw).hexdigest()[:24]
        hit = self._cache_get(sha)
        if hit is not None:
            return hit[0], sha
        wav = decode_audio_16k(raw, fmt_hint=fmt_hint)
        return self.encode_audio_waveform(wav, sha_tag=sha)

    @torch.inference_mode()
    def sample_audio_frame(
        self,
        hidden_state_f32: np.ndarray,
        temperature: float = 0.4,
        top_k: int | None = None,
        repetition_penalty: float = 1.2,
        history: list[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, bool, np.ndarray]:
        """
        Samples 1 speech frame (12 codebooks) from backbone hidden state [2048] float32.
        Returns: (codes [12] int64, is_eos bool, next_backbone_embed [2048] float32).
        """
        if not self.has_audio_out:
            raise ValueError("Loaded model does not support audio output")
        h = torch.from_numpy(np.asarray(hidden_state_f32, dtype=np.float32))
        codes = self.depth_decoder.sample_frame(
            h, temperature=temperature, top_k=top_k, repetition_penalty=repetition_penalty, history=history
        )
        is_eos = bool((codes == self.audio_eos_code).any().item())
        if is_eos:
            codes = torch.full_like(codes, self.audio_eos_code)
        offsets = torch.arange(self.num_codebooks, dtype=torch.long) * self.codebook_size
        nxt_emb = self.codebook_embedding(codes + offsets).sum(dim=0).float().numpy()
        return codes, is_eos, nxt_emb

    @torch.inference_mode()
    def decode_audio_frames_to_wav(self, frames: list[torch.Tensor]) -> bytes:
        if not self.has_audio_out or not frames:
            return wav_bytes_from_float32(np.zeros((2400,), dtype=np.float32), 24000)
        codes = torch.stack(frames, dim=0)  # [T, 12]
        wav = self.audio_codec.decode_codes(codes)
        return wav_bytes_from_float32(wav, self.audio_codec.sample_rate)
