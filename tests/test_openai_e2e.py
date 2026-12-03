#!/usr/bin/env python3
"""
Full End-to-End HTTP Verification Suite for xdna-engine OpenAI API Server (port 8098).
Tests ALL features live against the running FastAPI/Uvicorn server on AMD XDNA2 NPU:
  1. GET /health, GET /v1/models, GET /v1/models/{id}
  2. Non-streaming & SSE streaming /v1/chat/completions + /v1/completions
  3. Vision (image_url data URI) + Multi-Turn Vision Zero-Copy Radix Prefix Cache Hit!
  4. Video (video_url MP4 data URI with animated shapes + soundtrack audio!)
  5. Audio Output (modalities=["text", "audio"] -> 24 kHz WAV) + Audio Input (input_audio roundtrip transcription!)
  6. Tool Calling (tools + tool_choice + structured tool_calls JSON + multi-turn role="tool" follow-up, streaming & non-streaming!)
  7. Radix Prefix Caching on long system prompt (verify cached_tokens > 0 + dramatic TTFT speedup!)
  8. 8 Simultaneous Concurrent Streaming HTTP Requests (true B=8 continuous batching!)
  9. Auto Hot-Swap across all 3 target models: LFM3-Omni-2B -> LFM3-1.7B (thinking + tool call) -> d1-Omni-2B (vision) -> LFM3-Omni-2B!
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import subprocess
import tempfile
import time
import wave

import httpx
import numpy as np
from PIL import Image, ImageDraw


BASE = "http://127.0.0.1:8098"


def make_test_image_data_uri() -> str:
    img = Image.new("RGB", (512, 512), (20, 60, 200))
    draw = ImageDraw.Draw(img)
    draw.ellipse([100, 100, 412, 412], fill=(250, 220, 20), outline=(255, 255, 255), width=8)
    draw.rectangle([200, 200, 312, 312], fill=(220, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_test_video_data_uri() -> str:
    with tempfile.TemporaryDirectory() as td:
        mp4 = os.path.join(td, "clip.mp4")
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=green:size=256x256:duration=1:rate=8",
            "-f", "lavfi", "-i", "color=c=red:size=256x256:duration=1:rate=8",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2:sample_rate=16000",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-map", "2:a",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            mp4,
        ], check=True)
        raw = open(mp4, "rb").read()
    return "data:video/mp4;base64," + base64.b64encode(raw).decode("ascii")


async def stream_chat(client: httpx.AsyncClient, payload: dict) -> dict:
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    content, reasoning, tool_calls, usage = [], [], [], None
    finish_reason = None
    audio_obj = None
    t0 = time.perf_counter()
    ttft_ms = None
    async with client.stream("POST", f"{BASE}/v1/chat/completions", json=payload, timeout=120.0) as resp:
        assert resp.status_code == 200, f"HTTP {resp.status_code}: {await resp.aread()}"
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000
                    content.append(delta["content"])
                if delta.get("reasoning_content"):
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000
                    reasoning.append(delta["reasoning_content"])
                if delta.get("tool_calls"):
                    tool_calls.extend(delta["tool_calls"])
                if delta.get("audio"):
                    audio_obj = delta["audio"]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
    return {
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "usage": usage,
        "audio": audio_obj,
        "ttft_ms": ttft_ms or 0.0,
        "total_ms": (time.perf_counter() - t0) * 1000,
    }


async def main():
    async with httpx.AsyncClient(timeout=120.0) as client:
        # 1. Health & Models
        r = await client.get(f"{BASE}/health")
        assert r.status_code == 200
        h = r.json()
        print(f"[1. HEALTH] active={h['active_model']} status={h['status']} kv_blocks={h['kv_cache']['total_blocks']}")
        assert h["status"] == "ok" and h["active_model"] == "LFM3-Omni-2B"

        r = await client.get(f"{BASE}/v1/models")
        assert r.status_code == 200
        mids = [m["id"] for m in r.json()["data"]]
        print(f"[1. MODELS] {mids}")
        assert mids == ["LFM3-Omni-2B", "LFM3-1.7B", "d1-Omni-2B"]

        r = await client.get(f"{BASE}/v1/models/LiquidAI/LFM3-Omni-2B")
        assert r.status_code == 200 and r.json()["id"] == "LFM3-Omni-2B"

        # 2. Streaming Chat + /v1/completions
        sc = await stream_chat(client, {
            "model": "LFM3-Omni-2B",
            "messages": [{"role": "user", "content": "Reply with exactly: XDNA2 NPU online!"}],
            "max_tokens": 32,
            "temperature": 0.0,
        })
        print(f"[2. STREAM CHAT] ttft={sc['ttft_ms']:.1f}ms total={sc['total_ms']:.1f}ms out={sc['content']!r} usage={sc['usage']}")
        assert "XDNA2" in sc["content"] and sc["finish_reason"] == "stop"

        rc = await client.post(f"{BASE}/v1/completions", json={
            "model": "LFM3-Omni-2B",
            "prompt": "The capital of France is",
            "max_tokens": 16,
            "temperature": 0.0,
            "stop": ["."],
        })
        assert rc.status_code == 200
        cj = rc.json()
        print(f"[2. COMPLETIONS] out={cj['choices'][0]['text']!r} finish={cj['choices'][0]['finish_reason']}")
        assert "Paris" in cj["choices"][0]["text"]

        # 3. Vision + Multi-Turn Vision Prefix Cache Hit!
        img_uri = make_test_image_data_uri()
        v1_msgs = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": img_uri}},
                {"type": "text", "text": "List the shapes and colors in this image in one short sentence."},
            ],
        }]
        rv1 = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-Omni-2B", "messages": v1_msgs, "max_tokens": 48, "temperature": 0.0
        })
        assert rv1.status_code == 200
        v1 = rv1.json()
        v1_txt = v1["choices"][0]["message"]["content"]
        print(f"[3. VISION TURN 1] prefill={v1['xdna_metrics']['prefill_ms']}ms usage={v1['usage']} out={v1_txt!r}")
        assert any(w in v1_txt.lower() for w in ("blue", "yellow", "red"))

        v2_msgs = v1_msgs + [
            {"role": "assistant", "content": v1_txt},
            {"role": "user", "content": "What color is the small square in the center?"},
        ]
        rv2 = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-Omni-2B", "messages": v2_msgs, "max_tokens": 24, "temperature": 0.0
        })
        assert rv2.status_code == 200
        v2 = rv2.json()
        v2_txt = v2["choices"][0]["message"]["content"]
        v2_cached = v2["usage"]["prompt_tokens_details"]["cached_tokens"]
        print(f"[3. VISION TURN 2 PREFIX HIT] prefill={v2['xdna_metrics']['prefill_ms']}ms cached={v2_cached}/{v2['usage']['prompt_tokens']} out={v2_txt!r}")
        assert v2_cached >= 256 and "red" in v2_txt.lower()

        # 4. Video Input (animated green -> red MP4 with soundtrack!)
        vid_uri = make_test_video_data_uri()
        rvid = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-Omni-2B",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": vid_uri, "fps": 2.0, "max_frames": 8}},
                    {"type": "text", "text": "What colors appear in this short video?"},
                ],
            }],
            "use_audio_in_video": True,
            "max_tokens": 48,
            "temperature": 0.0,
        })
        assert rvid.status_code == 200
        vj = rvid.json()
        v_txt = vj["choices"][0]["message"]["content"]
        print(f"[4. VIDEO+AUDIO] prefill={vj['xdna_metrics']['prefill_ms']}ms prompt={vj['usage']['prompt_tokens']} out={v_txt!r}")
        assert any(w in v_txt.lower() for w in ("green", "red", "color"))

        # 5. Audio Output (24 kHz WAV) + Audio Input Roundtrip Transcription!
        ra_out = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-Omni-2B",
            "modalities": ["text", "audio"],
            "audio": {"voice": "default", "format": "wav"},
            "messages": [{"role": "user", "content": "Say: Good morning, welcome to Strix Halo."}],
            "max_tokens": 140,
            "temperature": 0.0,
        })
        assert ra_out.status_code == 200
        ao = ra_out.json()
        msg_ao = ao["choices"][0]["message"]
        assert "audio" in msg_ao and msg_ao["audio"]["data"]
        wav_bytes = base64.b64decode(msg_ao["audio"]["data"])
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr, nch, nf = wf.getframerate(), wf.getnchannels(), wf.getnframes()
            pcm = np.frombuffer(wf.readframes(nf), dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(pcm ** 2))) if len(pcm) else 0.0
        print(f"[5a. AUDIO OUT] transcript={msg_ao['audio']['transcript']!r} wav={len(wav_bytes)}B sr={sr}Hz dur={nf/sr:.2f}s rms={rms:.4f}")
        assert sr == 24000 and nch == 1 and rms > 0.005

        ra_in = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-Omni-2B",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": msg_ao["audio"]["data"], "format": "wav"}},
                    {"type": "text", "text": "Transcribe the spoken words in this audio clip accurately."},
                ],
            }],
            "max_tokens": 48,
            "temperature": 0.0,
        })
        assert ra_in.status_code == 200
        ai_txt = ra_in.json()["choices"][0]["message"]["content"]
        print(f"[5b. AUDIO IN ROUNDTRIP] transcription={ai_txt!r}")
        assert len(ai_txt.strip()) >= 5

        # 6. Radix Prefix Cache Speedup Test (Long System Prompt ~450 tok)
        long_sys = (
            "You are the flight computer for an orbital habitat. Follow every safety guideline precisely. "
            + ("Telemetry nominal across all thermal, solar, life-support, and attitude control loops. " * 25)
        )
        r_cold = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-Omni-2B",
            "messages": [{"role": "system", "content": long_sys}, {"role": "user", "content": "What is 9 * 9?"}],
            "max_tokens": 20, "temperature": 0.0,
        })
        assert r_cold.status_code == 200
        jc = r_cold.json()
        r_warm = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-Omni-2B",
            "messages": [{"role": "system", "content": long_sys}, {"role": "user", "content": "What is 6 * 7?"}],
            "max_tokens": 20, "temperature": 0.0,
        })
        assert r_warm.status_code == 200
        jw = r_warm.json()
        cold_pf = jc["xdna_metrics"]["prefill_ms"]
        warm_pf = jw["xdna_metrics"]["prefill_ms"]
        warm_cached = jw["usage"]["prompt_tokens_details"]["cached_tokens"]
        print(f"[6. PREFIX CACHE] COLD={cold_pf:.1f}ms (cached=0/{jc['usage']['prompt_tokens']}) -> WARM={warm_pf:.1f}ms (cached={warm_cached}/{jw['usage']['prompt_tokens']}, {cold_pf/max(0.1,warm_pf):.2f}x faster TTFT!)")
        assert warm_cached >= 350 and warm_pf < cold_pf

        # 7. 8 Simultaneous Concurrent Streaming HTTP Requests (True B=8 Batching!)
        prompts_8 = [
            "Write a 2-sentence summary of why the sky is blue.",
            "Write a 2-sentence summary of photosynthesis.",
            "Write a 2-sentence summary of gravity.",
            "Write a 2-sentence summary of DNA.",
            "Write a 2-sentence summary of electricity.",
            "Write a 2-sentence summary of plate tectonics.",
            "Write a 2-sentence summary of the water cycle.",
            "Write a 2-sentence summary of prime numbers.",
        ]
        t0 = time.perf_counter()
        res_8 = await asyncio.gather(*[
            stream_chat(client, {
                "model": "LFM3-Omni-2B",
                "messages": [{"role": "user", "content": q}],
                "max_tokens": 40,
                "temperature": 0.0,
            })
            for q in prompts_8
        ])
        dt_8 = time.perf_counter() - t0
        tot_tok_8 = sum(r["usage"]["completion_tokens"] for r in res_8)
        print(f"[7. 8 CONCURRENT HTTP STREAMS] {tot_tok_8} completion tok across 8 streams in {dt_8:.2f}s -> {tot_tok_8/dt_8:.1f} tok/s aggregate!")
        for i, r8 in enumerate(res_8):
            assert len(r8["content"]) > 15 and r8["finish_reason"] in ("stop", "length")
            print(f"    stream[{i}] ({r8['usage']['completion_tokens']} tok): {r8['content'][:70]!r}...")

        # 8. Hot-Swap -> LFM3-1.7B: Thinking + Streaming Tool Call + Multi-Turn Tool Response!
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current temperature and sky conditions for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "City name"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["location"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calculate",
                    "description": "Evaluate a math expression.",
                    "parameters": {
                        "type": "object",
                        "properties": {"expression": {"type": "string"}},
                        "required": ["expression"],
                    },
                },
            },
        ]
        t0 = time.perf_counter()
        tc_res = await stream_chat(client, {
            "model": "LFM3-1.7B",
            "messages": [{"role": "user", "content": "What is the current weather in Seattle in fahrenheit?"}],
            "tools": tools,
            "enable_thinking": True,
            "max_tokens": 256,
            "temperature": 0.0,
        })
        print(f"[8a. HOT-SWAP LFM3-1.7B STREAM TOOL CALL] ({(time.perf_counter()-t0):.2f}s incl swap) finish={tc_res['finish_reason']} tcs={tc_res['tool_calls']} reasoning_len={len(tc_res['reasoning'])}")
        assert tc_res["finish_reason"] == "tool_calls" and len(tc_res["tool_calls"]) >= 1
        tc0 = tc_res["tool_calls"][0]
        assert tc0["function"]["name"] == "get_weather"

        # Turn 2: feed role="tool" result back and verify natural grounded answer!
        r_tc2 = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-1.7B",
            "tools": tools,
            "enable_thinking": False,
            "messages": [
                {"role": "user", "content": "What is the current weather in Seattle in fahrenheit?"},
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": tc_res["reasoning"],
                    "tool_calls": [{"id": tc0["id"], "type": "function", "function": tc0["function"]}],
                },
                {"role": "tool", "tool_call_id": tc0["id"], "content": '{"temperature_f": 58, "condition": "Light Rain"}'},
            ],
            "max_tokens": 64,
            "temperature": 0.0,
        })
        assert r_tc2.status_code == 200
        tc2_txt = r_tc2.json()["choices"][0]["message"]["content"]
        print(f"[8b. MULTI-TURN TOOL RESPONSE] out={tc2_txt!r}")
        assert "58" in tc2_txt

        # 9. Hot-Swap -> d1-Omni-2B (Vision!) -> Back to LFM3-Omni-2B!
        rd1 = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "d1-Omni-2B",
            "messages": v1_msgs,
            "max_tokens": 48,
            "temperature": 0.0,
        })
        assert rd1.status_code == 200
        d1_txt = rd1.json()["choices"][0]["message"]["content"]
        print(f"[9a. HOT-SWAP d1-Omni-2B VISION] out={d1_txt!r}")
        assert any(w in d1_txt.lower() for w in ("blue", "yellow", "red"))

        # Swap back to LFM3-Omni-2B
        rbk = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LiquidAI/LFM3-Omni-2B",
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 12,
            "temperature": 0.0,
        })
        assert rbk.status_code == 200
        h_fin = (await client.get(f"{BASE}/health")).json()
        print(f"[9b. SWAP BACK + FINAL HEALTH] active={h_fin['active_model']} swaps={h_fin['model_swaps']} total_reqs={h_fin['total_requests']} total_tok={h_fin['total_generated_tokens']}")
        assert h_fin["active_model"] == "LFM3-Omni-2B" and h_fin["model_swaps"] == 3

        print("\n=== ALL 9 END-TO-END OPENAI API TESTS PASSED 100%! ===")


if __name__ == "__main__":
    asyncio.run(main())
