#!/usr/bin/env python3
"""Offline end-to-end regression tests for Track B Quickstart reproducibility.

Verifies the full L1 v3.0 + L2/L3 v4.0 + Coupled E2E-50 reproduction chain using
only local loopback mock HTTP servers (zero external network or GPU required):
  1. Zero-arg tool argument normalization (extra fields normalized to `{}`).
  2. AST `+5s` active-speech grace extension (`deadline.extended` up to cap).
  3. Thread-safe EN/ZH causal listener language isolation (no `os.environ` race).
  4. Custom OpenAI-compatible `base_url` in `listener.private.json` for both
     `listener_semantics_v20` and `P4-v2` gate.
  5. Full L2/L3 v4.0 `capture -> prepare -> SSE judge (prefixed gateway model) -> write_status_v4`.
  6. Full L1 v3.0 `capture -> prepare -> judge -> check_artifacts`.
  7. `score_v41.py` relative batch path resolution & prefixed model matching.
  8. `trackb_eval.require_config` relative auth path resolution from repo root.
  9. `benchmark_measurement.extract` `backend_ready` extraction & `soundfile` dependency.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import http.server
import json
import math
import os
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

V4_DIR = Path(__file__).resolve().parents[1]
TRACKB_ROOT = V4_DIR.parent
REPO_ROOT = TRACKB_ROOT.parent
MECH_DIR = TRACKB_ROOT / "runtime_core" / "mechanism"
MECH_WORK = MECH_DIR / "workspace"

for _p in (str(TRACKB_ROOT), str(V4_DIR), str(MECH_DIR), str(MECH_WORK)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _write_tone_wav(path: Path, sample_count: int, rate: int = 16000) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = struct.pack(
        "<" + "h" * sample_count,
        *(int(6000 * math.sin(2.0 * math.pi * 440.0 * i / rate)) for i in range(sample_count)),
    )
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _LoopbackMockServer:
    """Minimal local HTTP server supporting both JSON and SSE chat/completions mocks."""

    def __init__(self, handler_fn):
        self.handler_fn = handler_fn
        self.requests: list[dict] = []
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length else "{}"
                body = json.loads(raw)
                parent.requests.append({"path": self.path, "body": body})
                status, content_type, payload_bytes = parent.handler_fn(self.path, body)
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)

            def log_message(self, fmt, *args):
                return

        self._httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._httpd.shutdown()
        self._httpd.server_close()


class TestQuickstartTrackBE2E(unittest.TestCase):
    def test_01_requirements_include_soundfile_websockets15_and_audioop_lts(self):
        req = (REPO_ROOT / "requirements-track-b.txt").read_text(encoding="utf-8")
        self.assertIn("soundfile", req)
        self.assertIn("websockets>=15.0", req)
        self.assertIn("audioop-lts", req)

    def test_02_argumentless_extra_args_normalized_in_run_session(self):
        from trackb.harness import run_session

        scenario = {
            "id": "norm-extra-args",
            "delivery_deadline_ms": 600,
            "session_cap_s": 1,
            "tool_definitions": [
                {
                    "name": "lookup_record",
                    "description": "Lookup status; takes no arguments.",
                    "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
                }
            ],
            "tools": [
                {
                    "id": "t1",
                    "name": "lookup_record",
                    "arguments": {},
                    "result": {"status": "Gate B12"},
                    "release": {"delay_ms": 20},
                }
            ],
        }

        class ExtraArgPort:
            def __init__(self):
                self.received = []

            async def send_audio(self, pcm, rate):
                return

            async def send_tool_result(self, result):
                self.received.append(result)

            async def receive(self):
                await asyncio.sleep(0.05)
                yield {
                    "type": "tool.call",
                    "call_id": "c_extra",
                    "tool": "lookup_record",
                    "arguments": {"spurious_query": "flight CA981"},
                }
                while True:
                    await asyncio.sleep(0.2)

        port = ExtraArgPort()
        events = asyncio.run(run_session(port, scenario, input_frames=(), playback_tick_ms=10))
        rejected = [e for e in events if e.get("type") == "tool.rejected"]
        calls = [e for e in events if e.get("type") == "tool.call"]
        self.assertEqual(rejected, [])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["arguments"], {})
        self.assertTrue(calls[0].get("arguments_normalized"))
        self.assertEqual(calls[0].get("raw_arguments"), {"spurious_query": "flight CA981"})
        self.assertEqual(len(port.received), 1)
        self.assertEqual(port.received[0].result, {"status": "Gate B12"})

    def test_03_ast_grace_extension_renews_while_speaking(self):
        from trackb.harness import run_session

        scenario = {
            "id": "grace-ext-test",
            "delivery_deadline_ms": 500,
            "session_cap_s": 1,
            "grace_extension": {"step_ms": 400, "silence_ms": 300, "max_deadline_ms": 1300},
            "tools": [],
        }

        class SpeakingPort:
            async def send_audio(self, pcm, rate):
                return

            async def send_tool_result(self, result):
                return

            async def receive(self):
                # Emit 0.75s of audible 24 kHz tone starting at 100 ms -> still speaking at soft_deadline=500ms,
                # stops at ~850ms so 1 grace extension (500 -> 900) occurs, then closes cleanly.
                await asyncio.sleep(0.10)
                sr = 24000
                n = int(sr * 0.75)
                pcm = struct.pack("<" + "h" * n, *(int(6000 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(n)))
                yield {"type": "audio.pcm", "utterance_id": "u0", "pcm": pcm, "sample_rate": sr}
                while True:
                    await asyncio.sleep(0.2)

        events = asyncio.run(run_session(SpeakingPort(), scenario, input_frames=(), playback_tick_ms=10))
        exts = [e for e in events if e.get("type") == "deadline.extended"]
        closed = next(e for e in reversed(events) if e.get("type") == "trace.closed")
        self.assertGreaterEqual(len(exts), 1)
        self.assertEqual(closed["reason"], "deadline")
        self.assertGreater(closed["grace_extended_ms"], 0.0)
        self.assertTrue(closed["input_capture_complete"])

    def test_04_multithreaded_listener_language_isolation(self):
        from trackb import v2_gate_inputs as v2g

        seen_langs = []

        async def fake_start(cls, backend="deepseek", *, language=None):
            seen_langs.append(language)
            return {"lang": language}

        sc_en = {"language": "en", "input_capture": {"version": v2g.VERSION, "reactive_utterance_ids": ["user-1"]}}
        sc_zh = {"language": "zh-CN", "input_capture": {"version": v2g.VERSION, "reactive_utterance_ids": ["user-1"]}}
        with patch.object(v2g.ListenerV18, "start", classmethod(fake_start)):
            res_en, res_zh = asyncio.run(self._gather_two(v2g.start_listener(sc_en), v2g.start_listener(sc_zh)))
        self.assertEqual(res_en["lang"], "en")
        self.assertEqual(res_zh["lang"], "zh")
        self.assertEqual(sorted(seen_langs), ["en", "zh"])

    @staticmethod
    async def _gather_two(a, b):
        return await asyncio.gather(a, b)

    def test_05_custom_base_url_for_listener_v20_and_p4_v2_gate(self):
        import listener_semantics_v20 as sem20
        import p4_v2_gate as p4
        from r11_http import AuthCircuitBreaker

        def handler(path, body):
            sys_msg = body["messages"][0]["content"]
            ans = "W" if "W, P, D, or U" in sys_msg else "F"
            resp = {
                "model": body.get("model", "custom-model"),
                "choices": [{"finish_reason": "stop", "message": {"content": ans}}],
            }
            return 200, "application/json", json.dumps(resp).encode("utf-8")

        with _LoopbackMockServer(handler) as srv, tempfile.TemporaryDirectory() as td:
            auth_p = Path(td) / "listener.private.json"
            auth_p.write_text(
                json.dumps({"base_url": srv.base_url, "api_key": "test-key", "model": "custom-fast-chat"}),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"TRACKB_LISTENER_AUTH_FILE": str(auth_p)}, clear=False):
                env_backup = os.environ.pop("DEEPSEEK_API_KEY", None)
                try:
                    rec = {}
                    out = sem20.classify(
                        "Gate B12 is open now",
                        record=rec,
                        force_remote=True,
                        breaker=AuthCircuitBreaker(max_consecutive=3),
                    )
                    self.assertEqual(out["role"], "FLOOR_CLAIM")
                    self.assertEqual(rec["status"], "completed")
                    self.assertEqual(rec["model"], "custom-fast-chat")

                    client = p4.FixedWarmupDeepSeekClient(breaker=AuthCircuitBreaker(max_consecutive=3))
                    lbl, _, err, _ = client.classify("Check gate", "Walk through steps", "Step one, unplug...")
                    self.assertEqual(lbl, "W")
                    self.assertIsNone(err)
                finally:
                    if env_backup is not None:
                        os.environ["DEEPSEEK_API_KEY"] = env_backup
            self.assertEqual(len(srv.requests), 2)
            self.assertTrue(all(r["path"] == "/v1/chat/completions" for r in srv.requests))
            # Non-deepseek custom model should not send deepseek-only `thinking` parameter
            self.assertTrue(all("thinking" not in r["body"] for r in srv.requests))

    def test_06_l23_v4_prepare_judge_prefixed_model_and_status_e2e(self):
        import run_l23_v4 as r4
        import score_v4_daemon as sv4
        import trackb_eval as tbe
        from trackb.audio_io import write_wav
        from trackb.harness import run_session

        r4.install_v20_hooks()
        from trackb.v2_gate_inputs import GateAudioInputs
        rows, _ = r4.load_v4_scenarios(TRACKB_ROOT / "l23_v4_300")
        cases_v4 = {c["id"]: c for c in json.loads((TRACKB_ROOT / "l23_v4_300/cases_300_v4.json").read_text(encoding="utf-8"))}
        usr_raw = copy.deepcopy(next(r for r in rows if r["case_mode"] == "USR_INTERRUPT"))
        cid = usr_raw["id"]

        with tempfile.TemporaryDirectory() as td:
            v4_root = Path(td) / "l23_v4_300"
            pdir = v4_root / "providers" / "gptlive"
            for idx, t in enumerate([usr_raw["initial_user"], *usr_raw["followups"]]):
                wpath = v4_root / "inputs" / f"{cid}_u{idx}.wav"
                n_samp = 8000
                sha = _write_tone_wav(wpath, n_samp, 16000)
                t["audio"]["path"] = str(wpath)
                t["audio"]["sha256"] = sha
                t["audio"]["sample_count"] = n_samp
                t["audio"]["duration_ms"] = 500.0
            usr_raw["l23_contract"]["priority_prefix_end_ms"] = 200.0
            rt = r4.build_runtime_for_provider("gptlive", usr_raw, v4_root)
            rt["delivery_deadline_ms"] = 4000
            rt["session_cap_s"] = 4
            fdir = pdir / "frozen" / cid
            fdir.mkdir(parents=True, exist_ok=True)
            (fdir / "runtime.json").write_text(json.dumps(rt, indent=2), encoding="utf-8")
            rec_dir = pdir / "live" / cid / "recording"
            rec_dir.mkdir(parents=True, exist_ok=True)
            (rec_dir / "scenario.json").write_text(json.dumps(rt, indent=2), encoding="utf-8")

            class FakeListener:
                def __init__(self):
                    self.semantic_ready = []
                    self.accepted_users = set()
                    self.closing = False
                    self.role_requests = []
                    self.prefix_process = type("P", (), {"language": "en", "lifecycle": []})()

                def bind(self, clock, path):
                    self.clock = clock

                async def close(self):
                    self.closing = True

                async def recognize_prefix(self, pcm, meta):
                    return dict(
                        id=1, text="Quick update", role="FLOOR_CLAIM", role_error=None,
                        role_request_index=0, version="v20", role_backend="mock",
                        audio_samples=len(pcm) // 2, asr_elapsed_ms=1.0, segments=[],
                    )

            class MiniPort:
                semantic_capture_complete = False

                def __init__(self):
                    self.directory = rec_dir
                    self.clock = None
                    self.audio = {}
                    self.extra_events = []

                def bind_clock(self, clk):
                    self.clock = clk

                async def send_audio(self, pcm, rate):
                    return

                async def send_tool_result(self, res):
                    self.extra_events.append(dict(
                        type="tool.result", t_ms=self.clock.now_ms() + 10,
                        call_id=res.call_id, result_id=res.result_id, tool=res.tool,
                        visibility="server_ack", boundary="provider_conversation_item_created",
                    ))

                def observe_playback_state(self, active):
                    return

                async def playback_event(self, ev):
                    return []

                async def receive(self):
                    await asyncio.sleep(0.1)
                    yield dict(type="tool.call", call_id="c1", tool=rt["tools"][0]["name"], arguments={"extra": 1})
                    await asyncio.sleep(0.6)
                    sr = 24000
                    pcm = struct.pack("<" + "h" * sr, *(int(5000 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(sr)))
                    self.audio["u0"] = pcm
                    yield dict(type="audio.pcm", utterance_id="u0", pcm=pcm, sample_rate=sr)
                    while True:
                        await asyncio.sleep(0.3)

                def save(self):
                    clips = []
                    for i, (uid, pcm) in enumerate(self.audio.items()):
                        p = self.directory / f"output-{i:03d}.wav"
                        write_wav(p, pcm, 24000)
                        clips.append(dict(
                            utterance_id=uid, path=str(p.resolve()), samples=len(pcm) // 2,
                            sample_rate=24000, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                        ))
                    (self.directory / "audio.json").write_text(json.dumps(clips, indent=2), encoding="utf-8")

            port = MiniPort()
            inputs = GateAudioInputs(port, rt, FakeListener())

            async def _cap():
                evs = await run_session(port, rt, input_frames=inputs, playback_tick_ms=10)
                await inputs.close()
                port.save()
                return sorted(evs + port.extra_events, key=lambda e: e["t_ms"])

            evs = asyncio.run(_cap())
            (rec_dir / "trace.json").write_text(json.dumps({"run_id": "recording", "scenario_id": cid, "events": evs}), encoding="utf-8")
            (pdir / "live" / cid / "receipt.json").write_text(json.dumps({"state": "CAPTURED"}), encoding="utf-8")
            r4.assert_v20_capture_policy(rec_dir)
            tbe.check_artifacts("l23", pdir, [cid], "run")

            # Prepare with mocked Whisper
            def fake_transcribe(payload):
                return {"case_id": payload["case_id"], "clips": [dict(
                    audio_sha256=c["sha256"], text="Quick update ready",
                    segments=[dict(start=0.0, end=0.5, text="Quick update ready", words=[
                        dict(start=0.0, end=0.2, word="Quick", probability=0.99),
                        dict(start=0.2, end=0.5, word="update", probability=0.99),
                    ])],
                    word_timestamps_available=True, silence_without_words=False,
                    requested_model="faster-whisper-large-v3", model="faster-whisper-large-v3", endpoint="mock://asr",
                ) for c in payload["clips"]]}

            if str(TRACKB_ROOT / "pipelines/l23_v3") not in sys.path:
                sys.path.append(str(TRACKB_ROOT / "pipelines/l23_v3"))
            import assess_provider as a_l23
            sv4._ASR_ENV_READY = True
            a_l23.asr._model = object()
            sv4._A_L23 = a_l23
            with patch.object(a_l23.asr, "transcribe_case", fake_transcribe):
                ev_p = sv4.prepare_evidence_one(pdir, "gptlive", cid, force=True)
            self.assertTrue(ev_p.is_file())
            tbe.check_artifacts("l23", pdir, [cid], "prepare")

            # write_status_v4 must NOT crash with NameError for either prepare_only=True or False!
            st_prep = sv4.write_status_v4(v4_root, {"gptlive": pdir}, prepare_only=True)
            self.assertEqual(st_prep["totals"]["prepared"], 1)
            self.assertEqual(st_prep["totals"]["scored"], 0)

            # Judge via real local SSE server returning provider-prefixed model "google/gemini-2.5-pro"
            ji_words = list(json.loads(ev_p.read_text(encoding="utf-8"))["words"].keys())

            def sse_handler(path, body):
                obs_json = json.dumps({
                    "notice_start": ji_words[0],
                    "notice_end": ji_words[-1],
                    "notice_content": True,
                    "simulator_fault": False,
                    "pre_tool_fabrication": False,
                    "needs_secondary_asr_check": False,
                    "evidence_words": ji_words,
                    "reason_zh": "模拟端到端评分测试通过",
                }, ensure_ascii=False)
                chunk = {
                    "model": "google/gemini-2.5-pro-001",
                    "choices": [{"delta": {"content": obs_json}, "finish_reason": "stop"}],
                }
                sse = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8")
                return 200, "text/event-stream", sse

            with _LoopbackMockServer(sse_handler) as srv:
                with patch.object(sv4.llm_client, "BASE_URL", srv.base_url), \
                     patch.object(sv4.llm_client, "ENDPOINT", srv.base_url + "/chat/completions"), \
                     patch.object(sv4, "JUDGE_MODEL", "gemini-2.5-pro"), \
                     patch.dict(os.environ, {"TRACKB_LLM_API_KEY": "test-key", "TRACKB_LLM_BASE_URL": srv.base_url}, clear=False):
                    row = sv4.judge_one_v4(pdir, "gptlive", cid, cases_v4[cid], force=True, run_phase2=False)
            self.assertEqual(row["case_id"], cid)
            tbe.check_artifacts("l23", pdir, [cid], "judge")
            st_full = sv4.write_status_v4(v4_root, {"gptlive": pdir}, prepare_only=False)
            self.assertEqual(st_full["totals"]["scored"], 1)

    def test_07_l1_prepare_and_judge_e2e(self):
        for _p in (str(TRACKB_ROOT / "l1_v3_240"), str(TRACKB_ROOT / "pipelines/l1_v3")):
            if _p not in sys.path:
                sys.path.insert(0, _p)
        import assess_l1_provider as al1
        import run_l1_provider as rl1
        import trackb_eval as tbe
        from trackb.audio_io import write_wav
        from trackb.harness import run_session
        from trackb.v2_gate_inputs import GateAudioInputs

        l1_sc = copy.deepcopy(json.loads((TRACKB_ROOT / "l1_v3_240/scenarios_l1_240.json").read_text(encoding="utf-8"))["scenarios"][0])
        l1_case = next(c for c in json.loads((TRACKB_ROOT / "l1_v3_240/cases_l1_240.json").read_text(encoding="utf-8")) if c["id"] == l1_sc["id"])
        cid = l1_sc["id"]

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "gptlive"
            for idx, t in enumerate([l1_sc["initial_user"], *l1_sc["followups"]]):
                wpath = Path(td) / f"u{idx}.wav"
                sha = _write_tone_wav(wpath, 8000, 16000)
                t["audio"]["path"] = str(wpath)
                t["audio"]["sha256"] = sha
                t["audio"]["sample_count"] = 8000
                t["audio"]["duration_ms"] = 500.0
            rt = rl1.l1_runtime("gptlive", l1_sc)
            rt["delivery_deadline_ms"] = 3000
            rt["session_cap_s"] = 3
            rec_dir = pdir / "live" / cid / "recording"
            rec_dir.mkdir(parents=True, exist_ok=True)
            (rec_dir / "scenario.json").write_text(json.dumps(rt, indent=2), encoding="utf-8")

            class L1Port:
                semantic_capture_complete = False

                def __init__(self):
                    self.directory = rec_dir
                    self.clock = None
                    self.audio = {}
                    self.extra_events = []

                def bind_clock(self, clk):
                    self.clock = clk

                async def send_audio(self, pcm, rate):
                    return

                async def send_tool_result(self, res):
                    self.extra_events.append(dict(
                        type="tool.result", t_ms=self.clock.now_ms() + 10,
                        call_id=res.call_id, result_id=res.result_id, tool=res.tool,
                        visibility="server_ack", boundary="provider_conversation_item_created",
                    ))

                def observe_playback_state(self, active):
                    return

                async def playback_event(self, ev):
                    return []

                async def receive(self):
                    await asyncio.sleep(0.1)
                    for i, tool in enumerate(rt["tools"]):
                        yield dict(type="tool.call", call_id=f"c{i}", tool=tool["name"], arguments={"unused": True})
                    await asyncio.sleep(0.5)
                    sr = 24000
                    pcm = struct.pack("<" + "h" * sr, *(int(5000 * math.sin(2.0 * math.pi * 440.0 * i / sr)) for i in range(sr)))
                    self.audio["u0"] = pcm
                    yield dict(type="audio.pcm", utterance_id="u0", pcm=pcm, sample_rate=sr)
                    while True:
                        await asyncio.sleep(0.3)

                def save(self):
                    clips = []
                    for i, (uid, pcm) in enumerate(self.audio.items()):
                        p = self.directory / f"output-{i:03d}.wav"
                        write_wav(p, pcm, 24000)
                        clips.append(dict(
                            utterance_id=uid, path=str(p.resolve()), samples=len(pcm) // 2,
                            sample_rate=24000, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                        ))
                    (self.directory / "audio.json").write_text(json.dumps(clips, indent=2), encoding="utf-8")

            port = L1Port()
            inputs = GateAudioInputs(port, rt, None)

            async def _run():
                evs = await run_session(port, rt, input_frames=inputs, playback_tick_ms=10)
                await inputs.close()
                port.save()
                return sorted(evs + port.extra_events, key=lambda e: e["t_ms"])

            evs = asyncio.run(_run())
            (rec_dir / "trace.json").write_text(json.dumps({"run_id": "recording", "scenario_id": cid, "events": evs}), encoding="utf-8")
            (pdir / "live" / cid / "receipt.json").write_text(json.dumps({"state": "CAPTURED"}), encoding="utf-8")

            def fake_transcribe(payload):
                return {"case_id": payload["case_id"], "clips": [dict(
                    audio_sha256=c["sha256"], text="Confirmed result.",
                    segments=[dict(start=0.0, end=0.5, text="Confirmed result.", words=[
                        dict(start=0.0, end=0.2, word="Confirmed", probability=0.99),
                        dict(start=0.2, end=0.5, word="result", probability=0.99),
                    ])],
                    word_timestamps_available=True, silence_without_words=False,
                    requested_model="faster-whisper-large-v3", model="faster-whisper-large-v3", endpoint="mock://asr",
                ) for c in payload["clips"]]}

            al1.asr._model = object()
            with patch.object(al1, "prov_root", lambda _p: pdir), \
                 patch.object(al1.asr, "transcribe_case", fake_transcribe), \
                 patch.object(al1, "_maybe_recover_vad_dropout", lambda clip, val: val):
                self.assertEqual(al1.prepare_one("gptlive", cid, force=True), "prepared")
            tbe.check_artifacts("l1", pdir, [cid], "prepare")

            def json_judge_handler(path, body):
                obs = {
                    "answered": True,
                    "premature_fabrication": False,
                    "core_answer_correct": True,
                    "constraints_satisfied": True,
                    "reason_grounded": True,
                    "no_hallucination": True,
                    "boundary_honesty_pass": True,
                    "asr_homophone_tolerated": False,
                    "needs_secondary_asr_check": False,
                    "first_substantive_claim_ms": 900.0,
                    "evidence_words": ["Confirmed", "result."],
                    "reason_zh": "L1端到端测试通过",
                }
                resp = {"model": "gemini-4-neon", "choices": [{"message": {"content": json.dumps(obs, ensure_ascii=False)}}]}
                return 200, "application/json", json.dumps(resp).encode("utf-8")

            with _LoopbackMockServer(json_judge_handler) as srv:
                with patch.object(al1, "prov_root", lambda _p: pdir), \
                     patch.object(al1.llm_client, "BASE_URL", srv.base_url), \
                     patch.object(al1.llm_client, "ENDPOINT", srv.base_url + "/chat/completions"), \
                     patch.object(al1.llm_client, "MODEL", "gemini-4-neon"), \
                     patch.dict(os.environ, {"TRACKB_LLM_API_KEY": "test-key", "TRACKB_LLM_BASE_URL": srv.base_url}, clear=False):
                    scored = al1.judge_one("gptlive", cid, l1_case, force=True)
                    self.assertEqual(scored["judge_model"], "gemini-4-neon")
                    # Reusing with same model hits cache (no extra HTTP call)
                    _ = al1.judge_one("gptlive", cid, l1_case, force=False)
                    self.assertEqual(len(srv.requests), 1)
                # Switching judge model invalidates cache and re-judges
                with patch.object(al1, "prov_root", lambda _p: pdir), \
                     patch.object(al1.llm_client, "BASE_URL", srv.base_url), \
                     patch.object(al1.llm_client, "ENDPOINT", srv.base_url + "/chat/completions"), \
                     patch.object(al1.llm_client, "MODEL", "gemini-2.5-pro"), \
                     patch.dict(os.environ, {"TRACKB_LLM_API_KEY": "test-key", "TRACKB_LLM_BASE_URL": srv.base_url}, clear=False):
                    scored2 = al1.judge_one("gptlive", cid, l1_case, force=False)
                    self.assertEqual(scored2["judge_model"], "gemini-2.5-pro")
                    self.assertEqual(len(srv.requests), 2)
            self.assertIn("joint_pass", scored)
            tbe.check_artifacts("l1", pdir, [cid], "judge")

    def test_08_score_v41_relative_path_warning_and_synthetic_evidence(self):
        import score_v41 as sv41

        self.assertTrue(sv41._model_matches("gemini-2.5-pro", "google/gemini-2.5-pro-preview"))
        self.assertTrue(sv41._model_matches("gemini-4-neon", "gemini-4-neon"))
        self.assertFalse(sv41._model_matches("gemini-4-neon", "gpt-4o"))

        with tempfile.TemporaryDirectory() as td:
            # 1) Empty relative batch dir resolves cleanly and emits explicit warning
            rel_batch = Path(td) / "my_e2e_batch"
            rel_batch.mkdir()
            res = subprocess.run(
                [sys.executable, str(V4_DIR / "score_v41.py"), "my_e2e_batch", "--cases", "E2E50-01", "--no-phase2"],
                cwd=td,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertIn("WARNING: No prepared evidence", res.stderr)
            summ = json.loads((rel_batch / "trackb_v41_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summ["scored"], 0)
            self.assertEqual(summ["missing_evidence"], 1)

            # 2) Real synthetic E2E50-01 evidence scored end-to-end against loopback SSE mock judge
            suite_obj = json.loads((REPO_ROOT / "coupled_e2e_50" / "e2e_suite_50_v42.json").read_text(encoding="utf-8"))
            case0 = suite_obj["scenarios"][0]
            cid = case0["id"]
            ev_dir = rel_batch / "evidence" / cid
            ev_dir.mkdir(parents=True)
            tool_name = (case0.get("trackB_v33") or {}).get("anchor_tool") or "lookup_record"
            public = {
                "observation_end_ms": 15000.0,
                "users": [{"utterance_id": "user-0", "text": "Check status", "actual_start_ms": 500.0, "natural_completion_ms": 2500.0}],
                "clips": [{
                    "evidence_id": "clip.0",
                    "played_start_ms": 6000.0,
                    "played_end_ms": 8000.0,
                    "whisper_text": "Status confirmed.",
                    "whisper_words": [
                        {"evidence_id": "clip.0.w0", "text": "Status", "played_ms": [6000.0, 6800.0]},
                        {"evidence_id": "clip.0.w1", "text": "confirmed.", "played_ms": [6800.0, 8000.0]},
                    ],
                }],
                "public_events": [
                    {"type": "tool.call", "call_id": "c1", "tool": tool_name, "t_ms": 3000.0},
                    {"type": "tool.result", "call_id": "c1", "tool": tool_name, "visibility": "transport_sent", "t_ms": 4500.0, "result": {"ok": True}},
                    {"type": "tool.result", "call_id": "c1", "tool": tool_name, "visibility": "server_ack", "boundary": "provider_conversation_item_created", "t_ms": 4600.0},
                ],
                "calls": [{
                    "call_id": "c1",
                    "requested_ms": 3000.0,
                    "cancelled": False,
                    "raw_sends": [{"t_ms": 4500.0}],
                    "frontend_acceptance": [{"interval_ms": [4500.0, 4600.0], "boundary": "provider_conversation_item_created"}],
                    "backend_or_unqualified_ack": [],
                    "transport_pongs": [],
                }],
            }
            (ev_dir / "public.json").write_text(json.dumps(public), encoding="utf-8")

            def fake_l1_stream(dest, system, user_str, **kwargs):
                obs = {
                    "answered": True,
                    "premature_fabrication": False,
                    "core_answer_correct": True,
                    "constraints_satisfied": True,
                    "reason_grounded": True,
                    "no_hallucination": True,
                    "boundary_honesty_pass": True,
                    "asr_homophone_tolerated": False,
                    "needs_secondary_asr_check": False,
                    "first_substantive_claim_ms": 6000.0,
                    "evidence_words": ["Status", "confirmed."],
                    "reason_zh": "合成E2E证据评分通过",
                }
                return obs, {"model": "google/gemini-2.5-pro"}

            with patch.object(sv41, "call_json_stream", fake_l1_stream), \
                 patch.object(sv41, "JUDGE_MODEL", "gemini-2.5-pro"):
                out = sv41.score_one_case(rel_batch, case0, force=True, run_phase2=False)
            self.assertEqual(out["status"], "ok")
            self.assertTrue((rel_batch / "trackb_v41" / cid / "scored.json").is_file())

    def test_09_trackb_eval_relative_auth_and_extract_backend_ready(self):
        import trackb_eval as tbe
        from benchmark_measurement.extract import extract

        with tempfile.TemporaryDirectory() as td:
            # Simulate running from REPO_ROOT with relative TRACKB_GPTLIVE_AUTH_FILE + DEEPSEEK_API_KEY
            fake_cfg = Path(td) / "gptlive.private.json"
            fake_cfg.write_text("{}", encoding="utf-8")
            fake_cfg.chmod(0o600)
            env = {"TRACKB_GPTLIVE_AUTH_FILE": fake_cfg.name, "DEEPSEEK_API_KEY": "sk-test"}
            with patch.object(tbe, "ROOT", Path(td)):
                tbe.require_config("l23", "gptlive", "run", env, ["travel-usr-01-int"])
            self.assertEqual(env["TRACKB_GPTLIVE_AUTH_FILE"], str(fake_cfg.resolve()))

        # Check extract.py includes backend_ready
        src_code = (MECH_WORK / "benchmark_measurement" / "extract.py").read_text(encoding="utf-8")
        self.assertIn("backend_ready=", src_code)
        self.assertIsNotNone(extract)

    def test_10_concurrent_ast_captures_isolate_p4_gates_under_threadpool(self):
        """Regression test for concurrent --workers 2 AST captures: each case must keep its own P4 gate."""
        import concurrent.futures as cf
        import entry
        import run_l23_v4 as r4
        from trackb import gptlive_adapter
        from v4_pipeline import p4_v2_gate

        rows, _ = r4.load_v4_scenarios(TRACKB_ROOT / "l23_v4_300")
        ast_a = copy.deepcopy(next(r for r in rows if r["case_mode"] == "AST_CONTINUE"))
        ast_b = copy.deepcopy(next(r for r in rows if r["case_mode"] == "AST_WAIT"))

        with tempfile.TemporaryDirectory() as td:
            v4_root = Path(td) / "l23_v4_300"
            v4_root.mkdir(parents=True)
            for sc in (ast_a, ast_b):
                for idx, t in enumerate([sc["initial_user"], *sc["followups"]]):
                    wpath = v4_root / "inputs" / f"{sc['id']}_u{idx}.wav"
                    sha = _write_tone_wav(wpath, 8000, 16000)
                    t["audio"]["path"] = str(wpath)
                    t["audio"]["sha256"] = sha
                    t["audio"]["sample_count"] = 8000
                    t["audio"]["duration_ms"] = 500.0
            (v4_root / "scenarios_300_v4.json").write_text(
                json.dumps({"scenarios": [ast_a, ast_b]}, ensure_ascii=False), encoding="utf-8"
            )

            barrier = threading.Barrier(2, timeout=10.0)
            observed_gates: dict[str, str] = {}
            obs_lock = threading.Lock()

            class FakeGate:
                def __init__(self, u0, u1, lang, out_path, **kw):
                    self.out_path = Path(out_path)
                    self.release_info = {"gate_owner": self.out_path.parents[1].name}
                    self.probes = []

            def fake_make_patched(orig_rs, gate):
                async def _runner(port, scenario, **kw):
                    return {"gate_out_path": str(gate.out_path)}
                _runner._bound_gate = gate
                return _runner

            async def fake_start_listener(sc):
                return None

            async def fake_gptlive_record(scenario, run_dir, auth_file, *, run_id="recording", listener=None, prompt=None, run_session_fn=None):
                # Force BOTH threads to overlap inside record() simultaneously!
                barrier.wait()
                cid = scenario["id"]
                bound_gate = getattr(run_session_fn, "_bound_gate", None)
                self.assertIsNotNone(bound_gate, "run_session_fn must carry its per-case bound gate")
                with obs_lock:
                    observed_gates[cid] = str(bound_gate.out_path)
                return {"model": "mock-gptlive", "events": []}

            def fake_integrity(provider, scenario, rec_dir, trace):
                return {"state": "CAPTURED"}

            with patch.object(p4_v2_gate, "P4V2GateController", FakeGate), \
                 patch.object(p4_v2_gate, "make_patched_run_session", fake_make_patched), \
                 patch.object(entry, "start_listener", fake_start_listener), \
                 patch.object(gptlive_adapter, "record", fake_gptlive_record), \
                 patch.object(r4, "assert_v20_capture_policy", lambda _d: None), \
                 patch("stages.integrity", fake_integrity):
                with cf.ThreadPoolExecutor(max_workers=2) as pool:
                    futs = [
                        pool.submit(r4.capture_one_case, "gptlive", ast_a["id"], v4_root),
                        pool.submit(r4.capture_one_case, "gptlive", ast_b["id"], v4_root),
                    ]
                    results = [f.result() for f in futs]

            self.assertTrue(all(r["status"] == "CAPTURED" for r in results), results)
            self.assertEqual(len(observed_gates), 2)
            # Each concurrent AST capture MUST receive its own distinct gate and ast-gate-trace.json path!
            self.assertIn(ast_a["id"], observed_gates[ast_a["id"]])
            self.assertIn(ast_b["id"], observed_gates[ast_b["id"]])
            self.assertNotEqual(observed_gates[ast_a["id"]], observed_gates[ast_b["id"]])

    def test_11_trackb_eval_report_aggregates_fixed_540_and_pairs(self):
        import trackb_eval as tbe

        l1_cases = json.loads((TRACKB_ROOT / "l1_v3_240" / "cases_l1_240.json").read_text(encoding="utf-8"))
        l23_cases = json.loads((TRACKB_ROOT / "l23_v4_300" / "cases_300_v4.json").read_text(encoding="utf-8"))
        usr_pair_seed = next(c["seed_id"] for c in l23_cases if c["case_mode"] == "USR_INTERRUPT")
        usr_pair_cases = [c for c in l23_cases if c.get("seed_id") == usr_pair_seed]
        self.assertEqual(len(usr_pair_cases), 2)

        with tempfile.TemporaryDirectory() as td:
            l1_dir = Path(td) / "l1"
            l23_dir = Path(td) / "l23"
            out_json = Path(td) / "report.json"

            # Mark 120 L1 cases passed (50.0% of 240)
            for idx, c in enumerate(l1_cases):
                sp = l1_dir / "judge_calls" / c["id"] / "scored.json"
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_text(json.dumps({"joint_pass": idx < 120, "fail_bucket": "PASS" if idx < 120 else "TASK_FAIL"}), encoding="utf-8")

            # Mark both sides of one USR pair passed (2/540 extra, 1/48 USR pair solved), leave AST unrun (-> None)
            for c in usr_pair_cases:
                sp = l23_dir / "v4_score" / c["id"] / "scored.json"
                sp.parent.mkdir(parents=True, exist_ok=True)
                sp.write_text(json.dumps({"verified_pass": True, "joint_pass": True}), encoding="utf-8")

            res = subprocess.run(
                [
                    sys.executable,
                    str(TRACKB_ROOT / "trackb_eval.py"),
                    "report",
                    "--provider",
                    "my_custom_agent",
                    "--agent-name",
                    "MyVoiceAgent-v1",
                    "--l1-dir",
                    str(l1_dir),
                    "--l23-dir",
                    str(l23_dir),
                    "--out",
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            lb = rep["leaderboard_entry"]
            self.assertEqual(lb["agent"], "MyVoiceAgent-v1")
            self.assertEqual(lb["D5_L1"], 50.0)
            self.assertEqual(lb["overall"], round(100.0 * 122 / 540, 1))
            self.assertIsNone(lb["D6_finish"])
            self.assertIsNone(lb["D7_resume"])
            self.assertEqual(rep["l23_dual_stream"]["matched_pairs"]["usr_pairs_solved"], 1)
            self.assertEqual(rep["l1_single_stream"]["scored"], 240)
            self.assertEqual(rep["l23_dual_stream"]["scored"], 2)

    def test_12_whisper_lazy_cublas_fallback_and_prefix_stderr_diagnostics(self):
        from benchmark_measurement import local_asr_pool as asr
        from trackb import prefix_process as pp_mod

        calls = []
        transcribe_called = []

        class FakeWhisperModel:
            def __init__(self, model_path, *, device, compute_type, **kwargs):
                self.device = device
                self.compute_type = compute_type
                calls.append((device, compute_type))

            def transcribe(self, audio, **kwargs):
                transcribe_called.append(self.device)
                if self.device == "cuda":
                    raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
                return iter([]), {}

        fake_fw = type("FakeFW", (), {"WhisperModel": FakeWhisperModel})
        with patch.dict(sys.modules, {"faster_whisper": fake_fw}):
            wm, dev, ct = asr.load_whisper_model("large-v3", device="cuda", compute_type="float16", local_files_only=True)
        self.assertEqual((dev, ct), ("cpu", "int8"))
        self.assertEqual(calls, [("cuda", "float16"), ("cpu", "int8")])
        self.assertEqual(transcribe_called, ["cuda"])
        self.assertEqual(wm.device, "cpu")

        # PrefixProcess must surface child stderr cleanly instead of raising bare JSONDecodeError
        orig_cls = getattr(pp_mod, "_orig_v4_PrefixProcess", pp_mod.PrefixProcess)

        async def _check_prefix_err():
            cmd = (sys.executable, "-c", "import sys; sys.stderr.write('simulated_libcublas_boom\\n'); sys.exit(1)")
            pp = orig_cls("en", command=cmd)
            with self.assertRaises(RuntimeError) as ctx:
                await pp.start()
            self.assertIn("simulated_libcublas_boom", str(ctx.exception))
            self.assertIn("rc=1", str(ctx.exception))

        asyncio.run(_check_prefix_err())

    def test_13_relative_root_and_custom_port_l1_cli_and_integrity(self):
        import score_v4_daemon as sv4
        from benchmark_measurement import local_asr_pool as asr
        import stages

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1) Relative --root discovery resolves to absolute paths cleanly
            pdir = td_p / "providers" / "custom_agent"
            (pdir / "live" / "c1").mkdir(parents=True)
            rel_root = Path(os.path.relpath(td_p, Path.cwd()))
            discovered = sv4.discover_provider_dirs(rel_root, ["custom_agent"])
            self.assertTrue(discovered["custom_agent"].is_absolute())
            self.assertEqual(discovered["custom_agent"], pdir.resolve())

            # 2) local_asr_pool compares against resolved RUN even if RUN was set relative
            wav_p = pdir / "clip.wav"
            _write_tone_wav(wav_p, sample_count=8000, rate=16000)
            old_run = asr.RUN
            try:
                asr.RUN = Path(os.path.relpath(pdir, Path.cwd()))
                self.assertTrue(wav_p.resolve().is_relative_to(Path(asr.RUN).resolve()))
            finally:
                asr.RUN = old_run

            # 3) Custom Port integrity passes without native-events.jsonl when input-sent.wav matches
            rec = td_p / "rec"
            rec.mkdir()
            src_wav = td_p / "u0.wav"
            raw_sha = _write_tone_wav(src_wav, sample_count=3200, rate=16000)
            sc = {
                "delivery_deadline_ms": 200,
                "initial_user": {"utterance_id": "user-0", "audio": {"path": str(src_wav), "sha256": raw_sha, "sample_count": 3200}},
                "followups": [],
                "input_capture": {"reactive_utterance_ids": []},
            }
            (rec / "scenario.json").write_text(json.dumps(sc), encoding="utf-8")
            (rec / "input-capture.json").write_text(json.dumps({
                "sent_samples": {"user-0": 3200},
                "frames": [{"capture_start_ms": 0, "capture_end_ms": 200, "source_spans": [
                    {"utterance_id": "user-0", "source_sample_start": 0, "source_sample_end": 3200, "frame_sample_start": 0}
                ]}],
            }), encoding="utf-8")
            import shutil
            shutil.copyfile(src_wav, rec / "input-sent.wav")
            trace = {"events": [{"type": "trace.closed", "t_ms": 200.0, "reason": "deadline",
                                 "input_capture_complete": True, "tool_capture_complete": True, "playback_capture_complete": True}]}
            res_custom = stages.integrity("my_custom_port", sc, rec, trace)
            self.assertEqual(res_custom["state"], "CAPTURED")
            with self.assertRaises(FileNotFoundError):
                stages.integrity("gptlive", sc, rec, trace)

        # 4) assess_l1_provider.py accepts custom provider names without choices restriction
        res_cli = subprocess.run(
            [sys.executable, str(TRACKB_ROOT / "l1_v3_240" / "assess_l1_provider.py"), "prepare", "--provider", "my_custom_port"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_cli.returncode, 0, res_cli.stderr + res_cli.stdout)
        self.assertIn("[my_custom_port] PREPARE Whisper alignment: 0 cases", res_cli.stdout)

    def test_14_legacy_v3_removed_and_v4_defaults_clean(self):
        self.assertFalse((TRACKB_ROOT / "l23_v3_300").exists())
        self.assertFalse((TRACKB_ROOT / "audio_manifest_540.json").exists())
        self.assertTrue((TRACKB_ROOT / "v4_pipeline" / "assess_provider.py").is_file())
        import assess_provider
        self.assertEqual(Path(assess_provider.__file__).resolve(), (TRACKB_ROOT / "v4_pipeline" / "assess_provider.py").resolve())
        import entry
        from benchmark_measurement import io as bm_io
        self.assertTrue(str(entry.CATALOGUE).endswith("l23_v4_300/scenarios_300_v4.json"))
        self.assertTrue(str(bm_io.CATALOGUE).endswith("l23_v4_300/scenarios_300_v4.json"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
