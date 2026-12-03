#!/usr/bin/env python3
"""
Standalone Zero-GPU d1-Omni-2B Decision API Runtime on AMD XDNA2 NPU!
Compatible with BOTH:
  - TypeSafe / Jev Decision API (`POST /api/v1/decide` — `state`, `questions`, `assets`, `choice`/`noul`/`score(legend)`/`box`)
  - LiquidAI System One d1 API (`media`, `score(criteria)`, `choice(multiple=True)`, `text`/`number`/`date` pointer spans, `number(range=...)` estimates, `box`/`boxes`, `score_readout`, `abstain_below`, `set_size`)

Uses `models/d1-Omni-2B`'s exact pure-Python prompt/calibration/box/pointer/parsing logic
with a zero-overhead `tokenizers.Tokenizer` adapter and our native C `so4_engine_d1_forward`
(`d1_attention = "set"` bidirectional full-attention + causal conv/sliding-window on XDNA2 NPU)!
"""
from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import sys
import time
import types
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from tokenizers import Tokenizer

from chat_protocol import TOK_AUDIO, TOK_IMAGE, TOK_VIDEO


def _load_d1_native_package(hf_dir: str) -> types.ModuleType:
    """Loads pure-Python d1 decision modules from `hf_dir` into an isolated namespace (no transformers 5.19)."""
    pkg_name = "_d1_native_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [hf_dir]
    sys.modules[pkg_name] = pkg

    # Strict dependency order (all pure-Python + numpy/torch, zero transformers imports!)
    mod_order = [
        "grid",
        "json_spans",
        "parsing",
        "media",
        "box",
        "prompt",
        "calibration",
        "pointer",
        "api",
    ]
    for mname in mod_order:
        fpath = os.path.join(hf_dir, f"{mname}.py")
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mname}", fpath)
        assert spec and spec.loader, f"Missing d1 module {fpath}"
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.{mname}"] = mod
        spec.loader.exec_module(mod)
        setattr(pkg, mname, mod)
    return pkg


@dataclass
class _AddedTok:
    content: str
    special: bool


class _FastTokenizerAdapter:
    """Drop-in HuggingFace tokenizer interface backed directly by fast Rust `tokenizers.Tokenizer`."""

    def __init__(self, hf_dir: str, cfg: dict[str, Any]):
        tok_json_path = os.path.join(hf_dir, "tokenizer.json")
        self._tok = Tokenizer.from_file(tok_json_path)
        raw = json.loads(open(tok_json_path, "r", encoding="utf-8").read())

        self.bos_token = "<|startoftext|>"
        self.eos_token = "<|im_end|>"
        self.pad_token_id = int(cfg.get("text_config", {}).get("pad_token_id", 124893))
        self.all_special_tokens: list[str] = []
        self.added_tokens_decoder: dict[int, _AddedTok] = {}
        for item in raw.get("added_tokens", []):
            tid = int(item["id"])
            content = str(item["content"])
            special = bool(item.get("special", False))
            self.added_tokens_decoder[tid] = _AddedTok(content=content, special=special)
            if special:
                self.all_special_tokens.append(content)

        # d1 checkpoint configuration attributes read by `prompt.py` / `box.py` / `api.py`
        self.d1_codes = int(cfg.get("d1_codes", 2))
        self.d1_numbers = bool(cfg.get("d1_numbers", True))
        self.d1_box_edges = str(cfg.get("d1_box_edges") or "median")
        self.d1_prompt = int(cfg.get("d1_prompt", 1))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=skip_special_tokens)

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        enc = self._tok.encode(text, add_special_tokens=add_special_tokens)
        out: dict[str, Any] = {"input_ids": enc.ids}
        if return_offsets_mapping:
            out["offset_mapping"] = enc.offsets
        return out


def _normalize_jev_question(q: Any) -> Any:
    """
    Normalizes TypeSafe/Jev Decision API question dicts into LiquidAI d1 schema seamlessly:
      - `score` with `legend: [...]` -> maps `legend` -> `criteria`
      - `noul` with missing `instructions` -> falls back cleanly if `prompt`/`question` given
      - `choice` with `options` alias -> maps `options` -> `criteria`
    """
    if not isinstance(q, Mapping):
        return q
    out = dict(q)
    if "instructions" not in out:
        for alt in ("question", "prompt", "description"):
            if alt in out and out[alt]:
                out["instructions"] = out[alt]
                break
    qtype = out.get("type", "choice")
    if qtype == "score" and "criteria" not in out and "legend" in out:
        leg = out["legend"]
        if isinstance(leg, Mapping):
            # Ordered by numeric key if dict {"0": "Low", "1": "Med", ...}
            out["criteria"] = [str(leg[k]) for k in sorted(leg.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))]
        else:
            out["criteria"] = list(leg)
    if qtype == "choice" and "criteria" not in out and "options" in out:
        opts = out["options"]
        if isinstance(opts, Mapping):
            out["criteria"] = dict(opts)
        elif isinstance(opts, (list, tuple)):
            out["criteria"] = {str(o): str(o) for o in opts}
    return out


def _extract_media_items(
    media: Sequence[Any] | None = None,
    assets: Mapping[str, Any] | None = None,
) -> list[tuple[str, Any, dict[str, Any]]]:
    """
    Normalizes BOTH LiquidAI `media` list AND Jev `assets` map into ordered `(kind, source, opts)`.
    """
    items: list[tuple[str, Any, dict[str, Any]]] = []

    def _parse_one(entry: Any, default_kind: str = "image") -> tuple[str, Any, dict[str, Any]] | None:
        if entry is None:
            return None
        if isinstance(entry, str):
            kind = default_kind
            low = entry.lower()
            if low.startswith("data:audio/") or low.endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a")):
                kind = "audio"
            elif low.startswith("data:video/") or low.endswith((".mp4", ".mov", ".mkv", ".webm")):
                kind = "video"
            return (kind, entry, {})
        if isinstance(entry, Mapping):
            kind = str(entry.get("type") or default_kind).lower()
            if kind in ("image_url", "input_image"):
                kind = "image"
            elif kind in ("video_url",):
                kind = "video"
            elif kind in ("input_audio", "audio_url"):
                kind = "audio"
            src = (
                entry.get("url")
                or entry.get("data")
                or entry.get("path")
                or entry.get("image")
                or entry.get("audio")
                or entry.get("video")
                or entry.get("image_url")
                or entry.get("video_url")
                or entry.get("input_audio")
            )
            if isinstance(src, Mapping):
                src = src.get("url") or src.get("data") or src.get("path") or ""
            opts = {k: entry[k] for k in ("fps", "max_frames", "use_audio", "format") if k in entry}
            return (kind, src, opts)
        return (default_kind, entry, {})

    if assets:
        for _, v in assets.items():
            parsed = _parse_one(v, default_kind="image")
            if parsed is not None:
                items.append(parsed)
    if media:
        for entry in media:
            parsed = _parse_one(entry, default_kind="image")
            if parsed is not None:
                items.append(parsed)
    return items


class D1DecisionRuntime:
    """
    Single-pass calibrated System One decision engine for `d1-Omni-2B` on AMD XDNA2 NPU.
    Evaluates up to `set_size` (16) parallel typed questions per NPU forward pass with ZERO generated tokens!
    """

    def __init__(self, hf_dir: str, npu_model, omni_runtime):
        self.hf_dir = hf_dir
        self.npu = npu_model
        self.omni = omni_runtime
        with open(os.path.join(hf_dir, "config.json"), "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        self.pkg = _load_d1_native_package(hf_dir)
        self.tok = _FastTokenizerAdapter(hf_dir, self.cfg)
        cal_path = os.path.join(hf_dir, "calibration.json")
        self.calibration = self.pkg.calibration.Calibration.load(cal_path) if os.path.exists(cal_path) else None

        self.attention_mode = str(self.cfg.get("d1_attention", "set"))
        self.set_size = int(self.cfg.get("d1_set_size", 16))
        self.max_pixels = int(self.cfg.get("d1_vision_max_pixels", 1638400))
        self.state_style = self.pkg.prompt.DEFAULT_STATE_STYLE
        self.system = self.pkg.prompt.DEFAULT_SYSTEM
        self.lead = ""  # LFM3-Omni / d1-Omni uses empty lead right after `<|im_start|>assistant\n`!
        self.option_style = "desc"

        # Ensure d1_forward C API is bound
        lib = self.npu.lib
        lib.so4_engine_d1_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.so4_engine_d1_forward.restype = None

    def _encode_media_markup_and_embeds(
        self, media_items: list[tuple[str, Any, dict[str, Any]]]
    ) -> tuple[str, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        if not media_items:
            return "", [], [], []
        if self.omni is None or not self.omni.is_omni:
            raise ValueError("Multimodal decision inputs require OmniRuntime (d1-Omni-2B)")
        # Temporarily honor d1's higher vision pixel cap (1.64M px) for sharp box localization!
        orig_cap = self.omni.max_image_pixels
        self.omni.max_image_pixels = self.max_pixels
        markup_parts: list[str] = []
        img_embs: list[np.ndarray] = []
        vid_embs: list[np.ndarray] = []
        aud_embs: list[np.ndarray] = []
        try:
            for kind, src, opts in media_items:
                if kind == "image":
                    emb, _ = self.omni.encode_image(src)
                    img_embs.append(emb)
                    markup_parts.append("<|vision_start|>" + ("<|image|>" * emb.shape[0]) + "<|vision_end|>")
                elif kind == "audio":
                    emb, _ = self.omni.encode_audio(src, fmt_hint=str(opts.get("format", "wav")))
                    aud_embs.append(emb)
                    markup_parts.append("<|vision_start|>" + ("<|audio|>" * emb.shape[0]) + "<|vision_end|>")
                elif kind == "video":
                    fps = float(opts.get("fps", 2.0))
                    max_fr = int(opts.get("max_frames", 16))
                    u_aud = bool(opts.get("use_audio", False))
                    v_emb, ts, ptok, a_emb, _ = self.omni.encode_video(src, fps=fps, max_frames=max_fr, use_audio=u_aud)
                    vid_embs.append(v_emb)
                    bounds = None
                    if a_emb is not None and a_emb.shape[0] > 0:
                        aud_embs.append(a_emb)
                        n_at = a_emb.shape[0]
                        sec_per_tok = (160 * 8) / 16000.0
                        bounds = [0] + [min(n_at, round(t / sec_per_tok)) for t in ts[1:]] + [n_at]
                        bounds = [max(bounds[: i + 1]) for i in range(len(bounds))]
                    groups = []
                    for idx, t_sec in enumerate(ts):
                        g = f"<{t_sec:.1f} seconds><|vision_start|>" + ("<|video|>" * ptok) + "<|vision_end|>"
                        if bounds is not None and bounds[idx + 1] > bounds[idx]:
                            g += "<|audio|>" * (bounds[idx + 1] - bounds[idx])
                        groups.append(g)
                    markup_parts.append("<|vision_start|>" + "".join(groups) + "<|vision_end|>")
                else:
                    raise ValueError(f"Unsupported media type {kind!r}")
        finally:
            self.omni.max_image_pixels = orig_cap
        return "".join(markup_parts), img_embs, vid_embs, aud_embs

    def _pack_set(
        self,
        prefix: str,
        suffixes: list[str],
        header: str,
        slot_offsets: list[list[int]],
        first_ids: list[int],
    ) -> tuple[list[int], int, list[int], list[list[int]]]:
        """Exact mirror of `d1/attention.py::pack_set`."""
        ids = list(first_ids)
        first_suf_len = len(self.tok.encode(suffixes[0], add_special_tokens=False))
        state_len = len(ids) - first_suf_len
        question = [-1] * state_len + [1] * (len(ids) - state_len)
        ends = [[len(ids) - 1 + o for o in slot_offsets[0]]]
        for k, (suf, offs) in enumerate(zip(suffixes[1:], slot_offsets[1:]), 2):
            own = self.tok.encode(header + suf, add_special_tokens=False)
            ids.extend(own)
            question.extend([k] * len(own))
            ends.append([len(ids) - 1 + o for o in offs])
        return ids, state_len, question, ends

    def _scatter_media_embeds(
        self,
        ids: list[int],
        img_embs: list[np.ndarray],
        vid_embs: list[np.ndarray],
        aud_embs: list[np.ndarray],
    ) -> np.ndarray:
        emb = self.npu.embed(ids).copy()
        for tid, queue in ((TOK_IMAGE, img_embs), (TOK_VIDEO, vid_embs), (TOK_AUDIO, aud_embs)):
            if not queue:
                continue
            positions = [i for i, x in enumerate(ids) if x == tid]
            cat = np.concatenate(queue, axis=0)
            if len(positions) != cat.shape[0]:
                raise ValueError(f"d1 media token mismatch for {tid}: {len(positions)} tokens vs {cat.shape[0]} features")
            for k, pos in enumerate(positions):
                emb[pos] = cat[k]
        return np.ascontiguousarray(emb, dtype=np.float32)

    def decide(
        self,
        state: Any,
        questions: Mapping[str, Any],
        media: Sequence[Any] | None = None,
        assets: Mapping[str, Any] | None = None,
        score_readout: str = "median",
        abstain_below: float | None = None,
        set_size: int | None = None,
    ) -> dict[str, Any]:
        """
        Evaluates all named questions over `(state, media/assets)` in minimal single-pass XDNA2 NPU forwards!
        """
        t0 = time.perf_counter()
        prompt_mod = self.pkg.prompt
        api_mod = self.pkg.api
        pointer_mod = self.pkg.pointer

        if score_readout not in api_mod.SCORE_READOUTS:
            raise ValueError(f"score_readout must be one of {api_mod.SCORE_READOUTS}, got {score_readout!r}")
        if not isinstance(questions, Mapping) or not questions:
            raise ValueError("`questions` must be a non-empty JSON object mapping question names to specs")

        # Validate and convert every question (supporting both Jev & LiquidAI schemas)
        named_qs: dict[str, Any] = {}
        for qname, raw_q in questions.items():
            norm_q = _normalize_jev_question(raw_q)
            try:
                prompt_mod.check_question(norm_q, self.tok)
                named_qs[qname] = prompt_mod.as_question(norm_q)
            except ValueError as exc:
                raise ValueError(f"question {qname!r}: {exc}") from None

        q_names = list(named_qs.keys())
        q_list = list(named_qs.values())

        # Encode state media / assets once
        media_items = _extract_media_items(media=media, assets=assets)
        if any(isinstance(q, (prompt_mod.Box, prompt_mod.Boxes)) for q in q_list):
            n_imgs = sum(1 for k, _, _ in media_items if k == "image")
            if n_imgs != 1:
                raise ValueError(f"box/boxes questions require exactly 1 image in `assets`/`media`, found {n_imgs}")

        state_markup, state_img, state_vid, state_aud = self._encode_media_markup_and_embeds(media_items)
        prefix = prompt_mod.prefix_text(self.tok, state, self.tok.bos_token, self.state_style, self.system, state_markup)
        header = prompt_mod.question_header(self.tok, state)

        # Build per-question suffixes + slot offsets (+ any spoken question audio)
        suffixes: list[str] = []
        slot_offsets: list[list[int]] = []
        spoken_aud: list[list[np.ndarray]] = []
        for q in q_list:
            suf, offs = prompt_mod.suffix_layout(self.tok, q, self.lead, self.option_style)
            if isinstance(q.instructions, self.pkg.media.Media):
                # Replace SPOKEN placeholder with encoded audio tokens
                src = q.instructions.value
                a_emb, _ = self.omni.encode_audio(src)
                a_mk = "<|vision_start|>" + ("<|audio|>" * a_emb.shape[0]) + "<|vision_end|>"
                suf = suf.replace(self.pkg.media.SPOKEN, a_mk, 1)
                spoken_aud.append([a_emb])
            else:
                spoken_aud.append([])
            suffixes.append(suf)
            slot_offsets.append(offs)

        step = int(set_size) if (set_size is not None and set_size >= 1) else self.set_size
        if self.attention_mode != "set":
            step = 1

        total_input_tokens = 0
        raw_probs: dict[int, Any] = {}

        # Run packed sets of up to `step` (default 16) questions in ONE XDNA2 NPU forward pass each!
        for k0 in range(0, len(q_list), step):
            sub_qs = q_list[k0 : k0 + step]
            sub_sufs = suffixes[k0 : k0 + step]
            sub_offs = slot_offsets[k0 : k0 + step]
            sub_aud = [a for lst in spoken_aud[k0 : k0 + step] for a in lst]

            has_reads = any(isinstance(q, prompt_mod.Read) for q in sub_qs)
            first_text = prefix + sub_sufs[0]
            encoded_first = self.tok(first_text, add_special_tokens=False, return_offsets_mapping=has_reads)
            first_ids = encoded_first["input_ids"]

            if self.attention_mode == "set":
                ids, state_len, qids, ends = self._pack_set(prefix, sub_sufs, header, sub_offs, first_ids)
            else:
                ids = first_ids
                state_len = len(ids)
                qids = None
                ends = [[len(ids) - 1 + o for o in sub_offs[0]]]

            M = len(ids)
            if M > self.npu.lib.so4_engine_slot_get_pos.__closure__ if False else M > self.npu.max_seq if hasattr(self.npu, "max_seq") else False:
                pass
            total_input_tokens += M

            # Build per-slot descriptor list: (q_global_idx, slot_readout_q, token_pos)
            slots_meta: list[tuple[int, Any, int]] = []
            for local_i, (q_obj, end_list) in enumerate(zip(sub_qs, ends)):
                g_idx = k0 + local_i
                for sq, pos in zip(prompt_mod.question_slots(q_obj, self.tok), end_list):
                    slots_meta.append((g_idx, sq, pos))

            read_indices = [j for j, (_, sq, _) in enumerate(slots_meta) if isinstance(sq, prompt_mod.Position)]
            code_indices = [j for j, (_, sq, _) in enumerate(slots_meta) if not isinstance(sq, prompt_mod.Position)]

            # Prepare embeddings (text + scattered vision/video/audio!)
            emb = self._scatter_media_embeds(ids, state_img, state_vid, state_aud + sub_aud)

            # Pin ctypes buffers across C call!
            qids_c = (ctypes.c_int * M)(*qids) if qids is not None else None
            n_code = len(code_indices)
            code_pos_c = (ctypes.c_int * n_code)(*[slots_meta[j][2] for j in code_indices]) if n_code > 0 else None
            slot_logits_np = np.empty((n_code, self.npu.vocab_pad), dtype=np.float32) if n_code > 0 else None
            hidden_np = np.empty((M, self.npu.H), dtype=np.float32) if has_reads else None

            self.npu.lib.so4_engine_d1_forward(
                self.npu.eng,
                emb.ctypes.data,
                M,
                state_len,
                ctypes.cast(qids_c, ctypes.c_void_p) if qids_c is not None else 0,
                ctypes.cast(code_pos_c, ctypes.c_void_p) if code_pos_c is not None else 0,
                n_code,
                slot_logits_np.ctypes.data if slot_logits_np is not None else 0,
                hidden_np.ctypes.data if hidden_np is not None else 0,
            )

            # 1. Decode pointer Read spans (text / number / date) from hidden_np!
            if has_reads and read_indices and hidden_np is not None:
                st_pos = pointer_mod.state_positions(
                    self.tok, state, prefix, first_text, self.state_style, encoded=encoded_first
                )
                pmask = torch.tensor(st_pos.pointer_mask, dtype=torch.bool)
                width = len(st_pos.pointer_mask)
                h_t = torch.from_numpy(hidden_np)  # [M, H]
                state_h = h_t[:width].unsqueeze(0)  # [1, width, H]
                valid_m = pmask.unsqueeze(0)        # [1, width]
                # Group pairs of (start, end) read slots
                capped: dict[int, list[tuple[int, int, int]]] = {}
                for r_i in range(0, len(read_indices), 2):
                    j_s, j_e = read_indices[r_i], read_indices[r_i + 1]
                    g_idx = slots_meta[j_s][0]
                    cap = pointer_mod.SPAN_CAPS[q_list[g_idx].type]
                    capped.setdefault(cap, []).append((g_idx, slots_meta[j_s][2], slots_meta[j_e][2]))
                for cap, entries in capped.items():
                    q_vecs = torch.stack([
                        torch.stack([h_t[ps], h_t[pe]], dim=0) for _, ps, pe in entries
                    ], dim=0)  # [R, 2, H]
                    # Score [1, 2*R, H] against [1, width, H]
                    R = len(entries)
                    pos_lg = pointer_mod.position_logits(q_vecs.reshape(1, 2 * R, -1), state_h, valid_m)
                    pos_lg = pos_lg.reshape(R, 2, width)
                    at, found = pointer_mod.spans(pos_lg, max_tokens=cap)
                    for (g_idx, _, _), sp_pair, p_found in zip(entries, at.tolist(), found.tolist()):
                        raw_probs[g_idx] = {**st_pos.read(*sp_pair, max_tokens=cap), "found": float(p_found)}

            # 2. Decode code slots (noul, choice, multiple choice, score, estimate, box, boxes) from slot_logits_np!
            if n_code > 0 and slot_logits_np is not None:
                lg_t = torch.from_numpy(slot_logits_np[:, : self.npu.vocab_size])
                logz = lg_t - torch.logsumexp(lg_t, dim=-1, keepdim=True)
                slot_qs = [slots_meta[j][1] for j in code_indices]
                cals = [None if prompt_mod.typed(q_list[slots_meta[j][0]]) else self.calibration for j in code_indices]
                scored = prompt_mod.readouts(self.tok, slot_qs, logz, cals)
                for j, p_vec in zip(code_indices, scored):
                    g_idx = slots_meta[j][0]
                    q_obj = q_list[g_idx]
                    if isinstance(q_obj, prompt_mod.Choice) and q_obj.multiple:
                        raw_probs.setdefault(g_idx, []).append(p_vec[0])
                    elif isinstance(q_obj, (prompt_mod.Box, prompt_mod.Boxes)):
                        raw_probs.setdefault(g_idx, []).append(p_vec)
                    else:
                        raw_probs[g_idx] = p_vec

        # Convert calibrated probabilities into final typed JSON answers
        context_str = prompt_mod.state_text(state, self.state_style) if any(isinstance(q, prompt_mod.Read) for q in q_list) else ""
        answers: dict[str, Any] = {}
        for g_idx, (qname, q_obj) in enumerate(zip(q_names, q_list)):
            answers[qname] = api_mod.answer(
                q_obj,
                raw_probs[g_idx],
                score_readout=score_readout,
                abstain_below=abstain_below,
                context=context_str,
                calibration=self.calibration,
                edges=self.tok.d1_box_edges,
            )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "model": "d1-Omni-2B",
            "answers": answers,
            "usage": {
                "input_tokens": total_input_tokens,
                "output_tokens": 0,
            },
            "xdna_metrics": {
                "latency_ms": round(dt_ms, 2),
                "questions": len(q_list),
                "ms_per_decision": round(dt_ms / max(1, len(q_list)), 2),
                "attention_mode": self.attention_mode,
            },
        }
