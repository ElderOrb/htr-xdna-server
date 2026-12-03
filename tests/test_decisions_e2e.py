#!/usr/bin/env python3
"""
Live End-to-End Verification Suite for:
  1. INT8 Paged KV Cache (--kv-dtype int8, 2048 blocks = 32,768 tok in ~377 MiB!)
  2. TypeSafe/Jev-Compatible + LiquidAI System One Decisions API (POST /api/v1/decide & /api/v1/decide/batch)
     - noul, choice, choice(multiple=True), score (Jev `legend` & d1 `criteria`),
       extractive pointer Read (text/number/date + JSON path), Estimate (range/step),
       Vision `box` localization via `assets`, and Native Audio Decision!
  3. Three-Way Automatic Hot-Swap over HTTP:
       LFM3-Omni-2B (chat + speech synthesis)
         -> d1-Omni-2B (POST /api/v1/decide with model="jev-latest" + multimodal decisions)
         -> LFM3-1.7B (streaming thinking + tool calling on INT8 KV)
         -> LFM3-Omni-2B (chat on INT8 KV)
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import time

import httpx
from PIL import Image, ImageDraw


BASE = "http://127.0.0.1:8098"


def make_test_image_data_uri() -> str:
    # 512x512 blue background, yellow circle [100..412], red square in center [200..312] (~0.39..0.61)
    img = Image.new("RGB", (512, 512), (20, 60, 200))
    draw = ImageDraw.Draw(img)
    draw.ellipse([100, 100, 412, 412], fill=(250, 220, 20), outline=(255, 255, 255), width=8)
    draw.rectangle([200, 200, 312, 312], fill=(220, 20, 20))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


async def main():
    async with httpx.AsyncClient(timeout=180.0) as client:
        # 1. Verify /health reports kv_dtype == int8 and /v1/models advertises decisions on d1-Omni-2B
        h0 = (await client.get(f"{BASE}/health")).json()
        print(f"[1. HEALTH] active={h0['active_model']} kv_dtype={h0['kv_dtype']} kv_blocks={h0['kv_cache']['total_blocks']}")
        assert h0["status"] == "ok" and h0["kv_dtype"] == "int8" and h0["active_model"] == "LFM3-Omni-2B"

        models_resp = (await client.get(f"{BASE}/v1/models")).json()["data"]
        d1_entry = next(m for m in models_resp if m["id"] == "d1-Omni-2B")
        assert d1_entry["capabilities"]["decisions"] is True
        print(f"[1. MODELS] d1-Omni-2B capabilities={d1_entry['capabilities']}")

        # 2. Leg 1 (LFM3-Omni-2B on INT8 KV): Chat + 24 kHz Speech Synthesis (to test audio decision next!)
        r_omni = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-Omni-2B",
            "modalities": ["text", "audio"],
            "messages": [{"role": "user", "content": "Say: Good morning, welcome to Strix Halo."}],
            "max_tokens": 120,
            "temperature": 0.0,
        })
        assert r_omni.status_code == 200, r_omni.text
        omni_j = r_omni.json()
        wav_b64 = omni_j["choices"][0]["message"]["audio"]["data"]
        print(f"[2. LEG 1 LFM3-Omni-2B INT8-KV] transcript={omni_j['choices'][0]['message']['audio']['transcript']!r} wav_b64_len={len(wav_b64)}")

        # 3. Leg 2 (Auto Hot-Swap -> d1-Omni-2B via Jev-exact POST /api/v1/decide with model="jev-latest"!)
        t0 = time.perf_counter()
        r_jev = await client.post(f"{BASE}/api/v1/decide", json={
            "model": "jev-latest",
            "state": "My payout has been stuck in processing for 5 days. Please fix this immediately!",
            "questions": {
                "urgency_tier": {
                    "type": "score",
                    "instructions": "Rate the customer urgency level.",
                    "legend": ["Low", "Moderate", "Critical"],
                },
                "routing_department": {
                    "type": "choice",
                    "instructions": "Which department should handle this ticket?",
                    "criteria": {
                        "billing": "Payment and payout issues",
                        "technical": "App bugs or platform errors",
                        "general": "General inquiries",
                    },
                },
                "is_urgent": {
                    "type": "noul",
                    "instructions": "Does this text express urgency or frustration?",
                },
            },
        })
        assert r_jev.status_code == 200, r_jev.text
        jev = r_jev.json()
        print(f"[3a. JEV /api/v1/decide (incl hot-swap {(time.perf_counter()-t0):.2f}s)] metrics={jev['xdna_metrics']} usage={jev['usage']}")
        print(f"     answers={json.dumps(jev['answers'], indent=2)}")
        assert jev["usage"]["output_tokens"] == 0
        assert jev["answers"]["routing_department"]["choice"] == "billing"
        assert jev["answers"]["is_urgent"]["noul"] > 0.65
        assert jev["answers"]["urgency_tier"]["score"] >= 1.0

        # 3b. Rich Typed Decisions: multiple-choice + pointer Read (text & number w/ JSON path) + Estimate!
        invoice_state = {
            "customer": "Ada Lovelace",
            "invoice_id": "INV-2026-9042",
            "amount_due": "$1,450.00",
            "due_date": "2026-12-15",
            "notes": "Priority enterprise renewal; includes GPU-free NPU accelerator license and 24/7 support.",
        }
        r_typed = await client.post(f"{BASE}/api/v1/decide", json={
            "model": "d1-Omni-2B",
            "state": invoice_state,
            "questions": {
                "customer_name": {"type": "text", "instructions": "What is the customer's name?"},
                "invoice_amount": {"type": "number", "instructions": "What is the dollar amount due?", "unit": "USD"},
                "tags": {
                    "type": "choice",
                    "multiple": True,
                    "instructions": "Which tags apply to this invoice?",
                    "criteria": {
                        "enterprise": "Enterprise customer or priority renewal",
                        "support": "Includes support plan",
                        "refund": "Requests a refund or cancellation",
                    },
                },
                "priority_est": {
                    "type": "number",
                    "instructions": "Estimate deal importance from 0 to 100.",
                    "range": [0, 100],
                    "step": 10,
                },
            },
        })
        assert r_typed.status_code == 200, r_typed.text
        tj = r_typed.json()
        print(f"[3b. TYPED DECISIONS (warm d1)] metrics={tj['xdna_metrics']}")
        print(f"     answers={json.dumps(tj['answers'], indent=2)}")
        assert "Ada" in str(tj["answers"]["customer_name"]["text"])
        assert tj["answers"]["invoice_amount"]["number"] == 1450.0
        assert "enterprise" in tj["answers"]["tags"]["choices"] and "refund" not in tj["answers"]["tags"]["choices"]

        # 3c. Vision `box` Localization via Jev `assets`!
        img_uri = make_test_image_data_uri()
        r_box = await client.post(f"{BASE}/api/v1/decide", json={
            "model": "d1-Omni-2B",
            "state": None,
            "assets": {"main": img_uri},
            "questions": {
                "red_square": {"type": "box", "instructions": "Locate the red square in the center."},
                "has_yellow_circle": {"type": "noul", "instructions": "Is there a yellow circle in the image?"},
            },
        })
        assert r_box.status_code == 200, r_box.text
        bj = r_box.json()
        print(f"[3c. VISION BOX + NOUL] metrics={bj['xdna_metrics']}")
        print(f"     answers={json.dumps(bj['answers'], indent=2)}")
        assert bj["answers"]["has_yellow_circle"]["noul"] > 0.7
        assert bj["answers"]["red_square"]["found"] > 0.5 and bj["answers"]["red_square"]["box"] is not None
        box = bj["answers"]["red_square"]["box"]
        # True red square is [200..312]/512 = [0.391 .. 0.609]
        assert 0.25 <= box["left"] <= 0.50 and 0.50 <= box["right"] <= 0.75
        assert 0.25 <= box["top"] <= 0.50 and 0.50 <= box["bottom"] <= 0.75

        # 3d. Native Audio Decision on the 24 kHz WAV synthesized by LFM3-Omni-2B!
        r_aud = await client.post(f"{BASE}/api/v1/decide", json={
            "model": "d1-Omni-2B",
            "state": None,
            "media": [{"type": "audio", "data": wav_b64, "format": "wav"}],
            "questions": {
                "mentions_strix": {"type": "noul", "instructions": "Does the speaker say welcome to Strix Halo?"},
                "intent": {
                    "type": "choice",
                    "instructions": "Classify the spoken message.",
                    "criteria": {
                        "greeting": "A friendly greeting or welcome",
                        "complaint": "A customer complaint or bug report",
                        "weather": "A weather forecast",
                    },
                },
            },
        })
        assert r_aud.status_code == 200, r_aud.text
        aj = r_aud.json()
        print(f"[3d. NATIVE AUDIO DECISION] metrics={aj['xdna_metrics']}")
        print(f"     answers={json.dumps(aj['answers'], indent=2)}")
        assert aj["answers"]["intent"]["choice"] == "greeting" and aj["answers"]["mentions_strix"]["noul"] > 0.6

        # 3e. Batch Decisions API (`POST /api/v1/decide/batch`)
        r_bat = await client.post(f"{BASE}/api/v1/decide/batch", json={
            "model": "d1-Omni-2B",
            "requests": [
                {"state": "I love this product, 10/10!", "questions": {"pos": {"type": "noul", "instructions": "Is the sentiment positive?"}}},
                {"state": "This crashed and lost my work.", "questions": {"pos": {"type": "noul", "instructions": "Is the sentiment positive?"}}},
            ],
        })
        assert r_bat.status_code == 200, r_bat.text
        btj = r_bat.json()["results"]
        print(f"[3e. BATCH DECIDE] pos1={btj[0]['answers']['pos']['noul']:.3f} pos2={btj[1]['answers']['pos']['noul']:.3f}")
        assert btj[0]["answers"]["pos"]["noul"] > 0.65 and btj[1]["answers"]["pos"]["noul"] < 0.30

        # 4. Leg 3 (Auto Hot-Swap -> LFM3-1.7B on INT8 KV): Thinking + Tool Calling!
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}, "unit": {"type": "string"}},
                    "required": ["location"],
                },
            },
        }]
        r_17 = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-1.7B",
            "messages": [{"role": "user", "content": "What is the weather in Austin in fahrenheit?"}],
            "tools": tools,
            "enable_thinking": True,
            "max_tokens": 256,
            "temperature": 0.0,
        })
        assert r_17.status_code == 200, r_17.text
        j17 = r_17.json()
        print(f"[4. LEG 3 HOT-SWAP LFM3-1.7B INT8-KV] finish={j17['choices'][0]['finish_reason']} tcs={j17['choices'][0]['message'].get('tool_calls')}")
        assert j17["choices"][0]["finish_reason"] == "tool_calls"

        # 5. Leg 4 (Auto Hot-Swap back -> LFM3-Omni-2B on INT8 KV) + Final Health
        r_bk = await client.post(f"{BASE}/v1/chat/completions", json={
            "model": "LFM3-Omni-2B",
            "messages": [{"role": "user", "content": "Reply with: Three-way swap OK!"}],
            "max_tokens": 24,
            "temperature": 0.0,
        })
        assert r_bk.status_code == 200, r_bk.text
        hf = (await client.get(f"{BASE}/health")).json()
        print(f"[5. FINAL 3-WAY SWAP HEALTH] active={hf['active_model']} kv_dtype={hf['kv_dtype']} swaps={hf['model_swaps']} decisions={hf['total_decisions']} chats={hf['total_requests']}")
        assert hf["active_model"] == "LFM3-Omni-2B" and hf["model_swaps"] == 3 and hf["total_decisions"] >= 6

        print("\n=== ALL DECISIONS API + INT8 KV + 3-WAY HOT-SWAP TESTS PASSED 100%! ===")


if __name__ == "__main__":
    asyncio.run(main())
