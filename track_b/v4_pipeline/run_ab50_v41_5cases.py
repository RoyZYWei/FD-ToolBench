#!/usr/bin/env python3
"""Isolated AB50 v4.1 Orchestrator: 5-Case Recapture + Score + 45-Case Offline Merge & Summary.

Strictly isolated per-batch under `e2e-ab50-v41`:
- NEVER modifies legacy suite directories or `v3_pipeline/`.
- `--action capture`: captures ONLY the 5 revised cases (`E2E50-25, E2E50-27, E2E50-29, E2E50-33, E2E50-35`)
  using `e2e_suite_50_v41.json`, enforcing v4 dual-brain non-thinking params (`thinking={"type":"disabled"}`,
  `max_tokens >= 4096`, `temperature=0.0`) + `r11_http` short connections & 3-strike 401/402/403 circuit breaker
  across all 5 dual-brain entries (`sage`, `gander`, `venus`, `mossdeleg`, `duopra_deleg`).
- `--action score`: runs ASR evidence preparation (`assess_v4`), Track B scorer (`score_v41`), Track A rule scorer
  (`score_e2e` / `eval_track_a_one`), and `joint.truth_consistent` on the 5 recaptured cases.
- `--action merge`: offline-merges the 5 newly scored cases with the 45 reused cases from
  `e2e-ab50-v4-20261220/runs/<prov>_ab50_v4/` (deterministically re-scoring the 45 reused cases offline via
  `score_v41.py` to apply the `r17` `B8_CANCEL_STALE` native-cancel parity patch & `E2E50-36` `A2 -> A1` tag fix,
  ZERO recapture of the 45 cases), writing `AB50_V41_SUMMARY.json` & `AB50_V41_SUMMARY.md`.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import concurrent.futures as cf
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.error
import urllib.request
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
EXP = BASE / "experiments"
V4_BASE_ROOT = EXP / "e2e-ab50-v4-20261220"
V41_DEFAULT_ROOT = EXP / "e2e-ab50-v41-20261222"
V41_DEFAULT_SUITE = V41_DEFAULT_ROOT / "e2e_suite_50_v41.json"
V33_DIR = EXP / "e2e-ab50-v33"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from r11_http import (
    AUTH_ERROR_STATUSES,
    AuthCircuitBreaker,
    AuthCircuitOpenError,
    enforce_dual_brain_v4_params,
)

REVISED_5_CASES = ("E2E50-25", "E2E50-27", "E2E50-29", "E2E50-33", "E2E50-35")
TAG_FIX_CASE_ID = "E2E50-36"
DUAL_BRAIN_PROVIDERS = frozenset({"sage", "gander", "venus", "mossdeleg", "duopra_deleg"})

AB50_V41_MODELS = {
    "gptlive": {
        "v4_batch": "gptlive_ab50_v4",
        "v41_batch": "gptlive_ab50_v41",
        "display": "GPT Live",
        "arch": "Commercial End-to-End Native Realtime API",
        "tier": "Tier 1b (native tool-ACK)",
        "kind": "api",
    },
    "duplex1": {
        "v4_batch": "duplex1_ab50_v4",
        "v41_batch": "duplex1_ab50_v41",
        "display": "Gemini Live Duplex 1",
        "arch": "Commercial Async Full-Duplex Native API",
        "tier": "Tier 2 (transport PING/PONG)",
        "kind": "mac_bridge",
    },
    "gemini4": {
        "v4_batch": "gemini4_ab50_v4",
        "v41_batch": "gemini4_ab50_v41",
        "display": "Gemini 4 Live",
        "arch": "Commercial End-to-End Native Realtime API (WHEN_IDLE)",
        "tier": "Tier 2 (transport PING/PONG)",
        "kind": "mac_bridge",
    },
    "moss": {
        "v4_batch": "moss_ab50_v4",
        "v41_batch": "moss_ab50_v41",
        "display": "MOSS Live Direct",
        "arch": "Commercial End-to-End Native Realtime API",
        "tier": "Tier 1b (native tool-ACK)",
        "kind": "api",
    },
    "mossdeleg": {
        "v4_batch": "mossdeleg_ab50_v4",
        "v41_batch": "mossdeleg_ab50_v41",
        "display": "MOSS Live Delegation",
        "arch": "Commercial Voice Frontend + DeepSeek-v4.1-flash Backend (5 revised cases non-thinking 4096 + r11)",
        "tier": "Tier 1a/1b (delegation ready)",
        "kind": "api",
    },
    "qwen35plus": {
        "v4_batch": "qwen35plus_ab50_v4",
        "v41_batch": "qwen35plus_ab50_v41",
        "display": "Qwen3.5-Omni-Plus",
        "arch": "Commercial Native Streaming API (no native L3 self-interrupt)",
        "tier": "Tier 1b (native tool-ACK)",
        "kind": "api",
    },
    "qwen38": {
        "v4_batch": "qwen38_ab50_v4",
        "v41_batch": "qwen38_ab50_v41",
        "display": "Qwen3-Omni-Realtime (3.8)",
        "arch": "Commercial Native Streaming API (no native L3 self-interrupt)",
        "tier": "Tier 1b (native tool-ACK)",
        "kind": "api",
    },
    "seed": {
        "v4_batch": "seed_ab50_v4",
        "v41_batch": "seed_ab50_v41",
        "display": "Seed Live",
        "arch": "Commercial Half-Duplex Realtime API",
        "tier": "Tier 1b (native continuation)",
        "kind": "api",
    },
    "sage": {
        "v4_batch": "sage_ab50_v4",
        "v41_batch": "sage_ab50_v41",
        "display": "Sage-Interaction V0",
        "arch": "Open-Weights Local Dual-Brain (MiniCPM-o + DeepSeek-v4.1-flash)",
        "tier": "Tier 1a (dual_brain_backend_ready)",
        "kind": "local_sage",
    },
    "gander": {
        "v4_batch": "gander_ab50_v4",
        "v41_batch": "gander_ab50_v41",
        "display": "Gander V0",
        "arch": "Open-Weights Local Dual-Brain (Gander + DeepSeek-v4.1-flash)",
        "tier": "Tier 1b (native_worker_delivery_prefill)",
        "kind": "local_gander",
    },
    "duopra_deleg": {
        "v4_batch": "duopra_deleg_ab50_v4",
        "v41_batch": "duopra_deleg_ab50_v41",
        "display": "Duopra Delegation",
        "arch": "Open-Weights Local Dual-Brain (Duopra + DeepSeek-v4.1-flash)",
        "tier": "Tier 1a (dual_brain_backend_ready)",
        "kind": "local_duopra",
    },
    "duopra_direct": {
        "v4_batch": "duopra_direct_ab50_v4",
        "v41_batch": "duopra_direct_ab50_v41",
        "display": "Duopra Direct",
        "arch": "Open-Weights Local End-to-End Native",
        "tier": "Tier 1b (native_frontend_tool_result_ack)",
        "kind": "local_duopra",
    },
    "venus": {
        "v4_batch": "venus_ab50_v4",
        "v41_batch": "venus_ab50_v41",
        "display": "Realtime-Venus",
        "arch": "Open-Weights Local Gated Dual-Brain (Venus + DeepSeek)",
        "tier": "Tier 1b (native_tool_callback_resumed)",
        "kind": "api",
    },
}

PROVIDER_ALIASES = {
    "gpt": "gptlive",
    "duopra-deleg": "duopra_deleg",
    "duopra-direct": "duopra_direct",
    "qwen": "qwen38",
    "qwenplus": "qwen35plus",
}

HISTORICAL_45_VERIFICATION_NOTE = (
    "AB50 v4.1 仅对 5 道修订题面（E2E50-25/27/29/33/35）执行定向重采（新采入口统一非思考 max_tokens>=4096 与 r11），"
    "其余 45 题沿用 e2e-ab50-v4-20261220 现有录盘并离线合入 r17 B8_CANCEL_STALE 原生取消补丁及 E2E50-36 A2->A1 标签纠偏。"
    "AB50 历史 45 题中涉及双脑旧思考配置的情况正在单独核实中，本汇总不扩大 AB50 重测范围，也不宣称 50 题全量思考配置已统一。"
)

WF_KEYS = ["PASS", "W1_ACOUSTIC_FRONT", "W2_TOOL_STATE", "W3_ASYNC_TIMING", "W4_CONTENT_RECON_TRUTH"]
BLOCKS = ["L1", "L23_ASYNC", "B8_EXT"]
ENVS = ["customer_service", "in_car", "phone_v3", "smart_home"]
CATS = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
MODES_ORDER = [
    "L1-DSR", "L1-FA", "L1-CAA", "L1-DHA",
    "USR_INTERRUPT", "USR_WAIT",
    "AST_WAIT", "AST_CONTINUE", "AST_DISCARD_FULL", "AST_DISCARD_PARTIAL",
    "B8_CANCEL_STALE",
]


def _pin_v4_first() -> None:
    s = str(HERE)
    if s in sys.path:
        sys.path.remove(s)
    sys.path.insert(0, s)


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def normalize_provider(name: str) -> str:
    k = name.strip().lower()
    k = PROVIDER_ALIASES.get(k, k)
    if k not in AB50_V41_MODELS:
        raise ValueError(f"Unknown AB50 provider: {name!r} (valid: {sorted(AB50_V41_MODELS)})")
    return k


def normalize_case_ids(cases_arg: list[str] | None, default_ids: tuple[str, ...] = REVISED_5_CASES) -> list[str]:
    if not cases_arg:
        return list(default_ids)
    return [f"E2E50-{int(x):02d}" if x.isdigit() else x for x in cases_arg]


def load_v41_suite(suite_path: Path) -> list[dict]:
    """Load AB50 v4.1 suite and guarantee `E2E50-36` has `stress_axes.axis_a == 1`."""
    raw = json.loads(suite_path.read_text(encoding="utf-8"))
    scenarios = raw["scenarios"] if isinstance(raw, dict) and "scenarios" in raw else raw
    out = copy.deepcopy(scenarios)
    for sc in out:
        if sc.get("id") == TAG_FIX_CASE_ID:
            xa = sc.setdefault("x_annotations", {})
            sa = xa.setdefault("stress_axes", {})
            sa["axis_a"] = 1
    return out


def load_v41_audio_manifest(v41_root: Path, ab_suite_mod) -> dict:
    """Load merged audio manifest: original RELEASE manifest overlaid with v4.1 revised WAVs if present."""
    base_manifest = json.loads((ab_suite_mod.RELEASE / "audio_manifest.json").read_text(encoding="utf-8"))
    for fname in ("audio_manifest_v41.json", "audio_manifest.json"):
        v41_manifest_p = v41_root / fname
        if v41_manifest_p.exists():
            override = json.loads(v41_manifest_p.read_text(encoding="utf-8"))
            if isinstance(override, dict):
                # Support both flat {cid: entry} and wrapped {"cases": {cid: entry}}
                entries = override.get("cases") if isinstance(override.get("cases"), dict) else override
                for cid, entry in entries.items():
                    if isinstance(entry, dict):
                        base_manifest[cid] = entry
    return base_manifest


def _resolve_audio_path(v41_root: Path, orig_release: Path, rel_or_abs: str) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute() and p.exists():
        return p
    cand_v41 = v41_root / rel_or_abs
    if cand_v41.exists():
        return cand_v41
    return orig_release / rel_or_abs


def make_r11_mossdeleg_deepseek_caller(mc_mod, breaker: AuthCircuitBreaker, err_events: list):
    """Hardened v4.1 MOSS Delegation DeepSeek backend enforcing non-thinking + max_tokens>=4096 + r11 + breaker."""
    def _call(messages, tools, retries=6):
        breaker.check()
        api_key = mc_mod.load_backend_key()
        body = enforce_dual_brain_v4_params({
            "model": mc_mod.BACKEND_MODEL,
            "messages": messages,
            "max_tokens": 4096,
            "temperature": 0.0,
            "thinking": {"type": "disabled"},
        })
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last_err = None
        for att in range(1, retries + 1):
            breaker.check()
            t_req = time.monotonic()
            try:
                req = urllib.request.Request(
                    mc_mod.BACKEND_URL,
                    data=raw_body,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "Connection": "close",
                    },
                )
                with urllib.request.urlopen(req, timeout=16) as resp:
                    status = int(getattr(resp, "status", 200))
                    breaker.record_status(status)
                    return json.loads(resp.read().decode("utf-8"))
            except AuthCircuitOpenError:
                raise
            except urllib.error.HTTPError as exc:
                code = int(exc.code)
                detail = exc.read(300).decode("utf-8", errors="ignore")
                err_events.append({
                    "attempt": att,
                    "http_status": code,
                    "error": f"HTTP {code}: {detail[:180]}",
                    "elapsed_ms": round((time.monotonic() - t_req) * 1000.0, 1),
                })
                if code in AUTH_ERROR_STATUSES:
                    breaker.record_status(code, detail)
                    raise RuntimeError(f"MOSS DeepSeek non-retryable auth HTTP {code}: {detail}") from exc
                last_err = exc
            except Exception as exc:
                last_err = exc
                err_events.append({
                    "attempt": att,
                    "error": f"{type(exc).__name__}: {str(exc)[:180]}",
                    "elapsed_ms": round((time.monotonic() - t_req) * 1000.0, 1),
                })
            if att < retries:
                time.sleep(min(2.0 * att, 5.0))
        raise RuntimeError(f"MOSS DeepSeek v4.1 backend failed after {retries} retries: {last_err}")
    return _call


def run_capture_action(
    providers: list[str],
    target_cids: list[str],
    suite_path: Path,
    v41_root: Path,
    *,
    gpu: int = 0,
    workers: int = 2,
    retries: int = 3,
    force: bool = False,
) -> dict:
    """Capture ONLY the 5 revised AB50 cases into `e2e-ab50-v41-20261222/runs/<prov>_ab50_v41/`."""
    assert suite_path.exists(), f"Missing AB50 v4.1 suite: {suite_path}"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)

    for p in (V4_BASE_ROOT, V33_DIR):
        if str(p) not in sys.path:
            sys.path.append(str(p))

    import capture_v4 as cv4
    import suite as ab_suite
    import capture as ab_v33_cap
    _pin_v4_first()
    import p4_v2_gate as p4_v4

    # Redirect suite and v4.1 audio resolution cleanly in-process (zero mutation of frozen files on disk)
    orig_release = ab_suite.RELEASE
    ab_suite.SUITE = suite_path
    v41_manifest = load_v41_audio_manifest(v41_root, ab_suite)

    def _turn_v41(run, uid, audio, text):
        import subprocess
        import wave
        from benchmark_measurement.io import digest
        src = _resolve_audio_path(v41_root, orig_release, audio.get("wav") or audio["input_wav"])
        if audio.get("sha256"):
            assert digest(src).startswith(audio["sha256"]), f"WAV sha mismatch for {src}"
        dest = run / (uid + ".wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", "16000", str(dest)], check=True)
        with wave.open(str(dest)) as f:
            samples = f.getnframes()
        return dict(
            utterance_id=uid,
            text=text,
            audio=dict(path=str(dest), sha256=digest(dest), sample_rate=16000, sample_count=samples, duration_ms=samples / 16, channels=1),
        )

    # Patch v33 capture helpers to use v4.1 audio manifest + v4 p4_v2_gate (with r11 short connection & 3-strike breaker)
    ab_v33_cap.turn = _turn_v41
    sys.modules["p4_v2_gate"] = p4_v4
    cv4.P4V2GateController = p4_v4.P4V2GateController
    cv4.make_patched_run_session = p4_v4.make_patched_run_session
    cv4.DEFAULT_AST_GRACE_EXTENSION = p4_v4.DEFAULT_AST_GRACE_EXTENSION

    cases = load_v41_suite(suite_path)
    by_id = {c["id"]: c for c in cases}
    selected = [by_id[cid] for cid in target_cids]
    breaker = AuthCircuitBreaker(max_consecutive=3)
    report: dict[str, dict] = {}

    for prov in providers:
        meta = AB50_V41_MODELS[prov]
        batch_dir = v41_root / "runs" / meta["v41_batch"]
        batch_dir.mkdir(parents=True, exist_ok=True)
        kind = meta["kind"]

        # Enforce dual-brain v4 non-thinking 4096 env hints for Venus / Duopra / Gander / Sage / MOSS Deleg
        if prov in DUAL_BRAIN_PROVIDERS:
            os.environ["TRACKB_DUAL_BRAIN_THINKING"] = "disabled"
            os.environ["TRACKB_DUAL_BRAIN_MAX_TOKENS"] = "4096"
            os.environ["TRACKB_DUAL_BRAIN_TEMPERATURE"] = "0.0"

        if kind in ("api", "mac_bridge"):
            if kind == "mac_bridge" and sys.stdin.isatty():
                report[prov] = {
                    "status": "NEEDS_MAC_BRIDGE_STDIN",
                    "batch_dir": str(batch_dir),
                    "note": f"Pipe {prov} Mac WS bridge stdin/stdout with --action capture --providers {prov} --cases {' '.join(target_cids)}",
                }
                print(f"[AB50-V41 CAPTURE] {prov}: requires Mac WS bridge stdio piping; skipping interactive tty", flush=True)
                continue

            async def _run_api_prov():
                res_list = []
                # Patch audio manifest lookup inside ab_v33_cap.prepare
                orig_read = ab_v33_cap.read
                def _read_with_v41_manifest(p):
                    if Path(p).name == "audio_manifest.json":
                        return v41_manifest
                    return orig_read(p)

                with patch.object(ab_v33_cap, "read", _read_with_v41_manifest):
                    if prov == "mossdeleg":
                        moss_orig = EXP / "trackb-moss-live-delegation-dsh41f-v19-20261215"
                        if str(moss_orig) not in sys.path:
                            sys.path.append(str(moss_orig))
                        import moss_capture as mc
                        _pin_v4_first()
                        err_evs = []
                        v41_ds = make_r11_mossdeleg_deepseek_caller(mc, breaker, err_evs)
                        orig_run_sess = cv4._run_provider_session

                        async def _patched_mossdeleg_session(p_name, s, prompt, run_dir, listener, gate):
                            if p_name != "mossdeleg":
                                return await orig_run_sess(p_name, s, prompt, run_dir, listener, gate)
                            rec_dir = run_dir / "recording"
                            rec_dir.mkdir(parents=True, exist_ok=True)
                            prompt_cfg = cv4.build_mossdeleg_prompt_cfg(mc, s, prompt)
                            from benchmark_measurement.io import write as _io_write
                            _io_write(rec_dir / "scenario.json", s)
                            api_key = mc.load_moss_key()
                            ws, init_meta, init_log = await mc.connect_and_init_moss(api_key, prompt_cfg)
                            _io_write(rec_dir / "ready.json", init_meta)
                            port = mc.MossDelegationPort(ws, rec_dir, prompt_cfg, init_meta, init_log, s)
                            inputs = cv4.InputsV4(port, s, listener)
                            patched_rs = p4_v4.make_patched_run_session(cv4.harness.run_session, gate) if gate is not None else cv4.harness.run_session
                            try:
                                with patch.object(mc, "call_deepseek_backend", v41_ds), \
                                     patch.object(cv4.harness, "MockToolController", cv4.BrokerV4):
                                    events = await patched_rs(port, s, input_frames=inputs, playback_tick_ms=10)
                            finally:
                                await inputs.close()
                                await port.close_session()
                                port.save()
                            if err_evs:
                                _io_write(rec_dir / "backend-attempt-errors.json", err_evs)
                            trace = {
                                "run_id": "recording",
                                "scenario_id": s["id"],
                                "model": init_meta.get("actual_model_id") or mc.MOSS_MODEL_ID,
                                "provider": "moss_live_delegation_dsh41f",
                                "backend": {
                                    "provider": "moss",
                                    "model": mc.MOSS_MODEL_ID,
                                    "actual_model_id": init_meta.get("actual_model_id"),
                                    "backend_model": mc.BACKEND_MODEL,
                                    "thinking": "disabled",
                                    "max_tokens": 4096,
                                    "temperature": 0.0,
                                    "adapter": "ab50-v41-mossdeleg-r11",
                                },
                                "events": sorted(events + port.extra_events, key=lambda e: e["t_ms"]),
                            }
                            _io_write(rec_dir / "trace.json", trace)
                            return trace

                        with patch.object(cv4, "_run_provider_session", _patched_mossdeleg_session):
                            for sc in selected:
                                res_list.append(await cv4.capture_one_case(prov, sc, batch_dir, retries=retries, force=force))
                    else:
                        if prov == "venus" and not os.environ.get("VENUS_CLIENT_CONFIG"):
                            import subprocess
                            venus_root = Path(os.environ.get("VENUS_REPO_ROOT", "Realtime-Venus"))
                            venus_py = os.environ.get("VENUS_PYTHON", sys.executable)
                            venus_cfg = os.environ.get("VENUS_BENCHMARK_HARNESS_CONFIG", str(venus_root / "benchmarks/harness-fdb-v3.json"))
                            ds_auth_path = Path(os.environ.get("TRACKB_LISTENER_AUTH_FILE", str(BASE / "config/listener.private.json")))
                            ds_auth = json.loads(ds_auth_path.read_text(encoding="utf-8"))
                            ds_key = ds_auth["api_key"].strip()
                            overlay_dir = v41_root / "_venus_r11_overlay"
                            overlay_dir.mkdir(parents=True, exist_ok=True)
                            (overlay_dir / "sitecustomize.py").write_text(
                                '''"""Isolated AB50 v4.1 r11 + non-thinking 4096 + 3-strike breaker overlay for Realtime-Venus."""
import asyncio, copy, json, os, threading
if os.environ.get("VENUS_R11_HARDEN") == "1":
    def _install():
        try:
            import httpx
            from harness.llm import deepseek as dsm
        except Exception:
            return
        if getattr(dsm.DeepSeekBackend, "_v41_r11_patched", False):
            return
        _lock = threading.Lock()
        _st = {"consec_auth": 0, "open": False}
        async def _hardened_chat(self, messages, *, tools=(), json_mode=False):
            with _lock:
                if _st["open"]:
                    raise RuntimeError("AuthCircuitOpenError: 3 consecutive HTTP 401/402/403")
            key = os.environ.get("DEEPSEEK_API_KEY", "").strip() or self.config.resolved_key()
            if not key:
                raise RuntimeError("DeepSeek API key missing")
            max_tok = max(4096, int(getattr(self.config, "max_tokens", 4096) or 4096))
            body = {
                "model": self.model_name,
                "messages": messages,
                "stream": False,
                "max_tokens": max_tok,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
            }
            if tools:
                body["tools"] = list(tools)
            elif json_mode:
                body["response_format"] = {"type": "json_object"}
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            base_u = os.environ.get("VENUS_DEEPSEEK_BASE_URL_OVERRIDE", "").strip() or self.config.base_url
            url = base_u.rstrip("/") + "/chat/completions"
            headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "Connection": "close"}
            last_err = None
            for att in range(1, 6):
                try:
                    async with httpx.AsyncClient(
                        timeout=httpx.Timeout(12.0, connect=6.0),
                        limits=httpx.Limits(max_keepalive_connections=0, max_connections=4),
                        trust_env=False,
                        follow_redirects=False,
                        transport=self._transport,
                    ) as cl:
                        async with asyncio.timeout(13.0):
                            resp = await cl.post(url, content=encoded, headers=headers)
                    if resp.is_success:
                        with _lock:
                            _st["consec_auth"] = 0
                        data = resp.json()
                        choice = data["choices"][0]
                        if choice["finish_reason"] not in {"stop", "tool_calls"}:
                            raise ValueError("truncated/blocked")
                        orig = choice["message"]
                        if orig.get("role") != "assistant":
                            raise ValueError("invalid role")
                        msg = {k: copy.deepcopy(orig[k]) for k in ("role", "content", "tool_calls", "reasoning_content") if k in orig}
                        calls = msg.get("tool_calls") or []
                        if not isinstance(calls, list) or (not calls and not isinstance(msg.get("content"), str)):
                            raise ValueError("no answer")
                        if not calls and (choice["finish_reason"] == "tool_calls" or not msg["content"].strip()):
                            raise ValueError("empty answer")
                        return {"message": msg, "model": data.get("model", self.model_name), "request_id": data.get("id", ""), "usage": data.get("usage", {})}
                    if resp.status_code in (401, 402, 403):
                        with _lock:
                            _st["consec_auth"] += 1
                            if _st["consec_auth"] >= 3:
                                _st["open"] = True
                        raise RuntimeError(f"DeepSeek auth HTTP {resp.status_code}")
                    if resp.status_code in (429, 500, 502, 503, 504) and att < 5:
                        last_err = f"HTTP {resp.status_code}"
                        await asyncio.sleep(1.2 * att)
                        continue
                    raise RuntimeError(f"DeepSeek HTTP {resp.status_code}")
                except (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException, httpx.HTTPError) as exc:
                    last_err = type(exc).__name__
                    if att < 5:
                        await asyncio.sleep(1.2 * att)
                        continue
                    raise RuntimeError(f"DeepSeek transport failed after 5 retries: {last_err}") from None
            raise RuntimeError(f"DeepSeek transport failed: {last_err}")
        dsm.DeepSeekBackend.chat = _hardened_chat
        dsm.DeepSeekBackend._v41_r11_patched = True
    _install()
''',
                                encoding="utf-8",
                            )
                            r11_overlay = str(overlay_dir)
                            bridge_dir = V4_BASE_ROOT / "_venus_ab50_bridge"
                            native_port = 8032 + gpu
                            bridge_port = 18032 + gpu
                            art_root = v41_root / f"_venus_bridge_artifacts_gpu{gpu}"
                            for sub in ("cache", "hf-modules", "http-audit", "prompts", "tmp", "workspaces"):
                                (art_root / sub).mkdir(parents=True, exist_ok=True)
                            orig_cfg = json.loads((bridge_dir / "venus-client-config-gpu0.json").read_text(encoding="utf-8"))
                            client_cfg_p = v41_root / f"_venus_client_config_gpu{gpu}.json"
                            atomic_write_json(client_cfg_p, {
                                "endpoint": f"ws://127.0.0.1:{bridge_port}/ws/benchmark",
                                "expected_backend_config_sha256": orig_cfg["expected_backend_config_sha256"],
                            })
                            ds_base_override = os.environ.get("VENUS_DEEPSEEK_BASE_URL_OVERRIDE", "https://api.deepseek.com/v1")
                            srv_env = dict(
                                os.environ,
                                CUDA_VISIBLE_DEVICES=str(gpu),
                                VENUS_BENCHMARK_HARNESS_CONFIG=venus_cfg,
                                DEEPSEEK_API_KEY=ds_key,
                                VENUS_DEEPSEEK_BASE_URL_OVERRIDE=ds_base_override,
                                VENUS_R11_HARDEN="1",
                                PYTHONPATH=f"{r11_overlay}:{venus_root}:{os.environ.get('PYTHONPATH', '')}",
                            )
                            br_env = dict(
                                os.environ,
                                CUDA_VISIBLE_DEVICES="",
                                VENUS_FORMAL_ARTIFACT_ROOT=str(art_root),
                                SERVICE_VARIANT="V0",
                                VENUS_NATIVE_BASE_URL=f"http://127.0.0.1:{native_port}",
                                VENUS_BRIDGE_PORT=str(bridge_port),
                                VENUS_BENCHMARK_HARNESS_CONFIG=venus_cfg,
                                DEEPSEEK_API_KEY=ds_key,
                                VENUS_DEEPSEEK_BASE_URL_OVERRIDE=ds_base_override,
                                VENUS_R11_HARDEN="1",
                                PYTHONPATH=f"{r11_overlay}:{venus_root}:{bridge_dir}:{os.environ.get('PYTHONPATH', '')}",
                            )
                            srv_log = (v41_root / f"venus_server_gpu{gpu}.log").open("ab")
                            br_log = (v41_root / f"venus_bridge_gpu{gpu}.log").open("ab")
                            srv_p = subprocess.Popen(
                                [
                                    venus_py, "-u", "-m", "demos.model.server",
                                    "--model-type", "omni",
                                    "--model-path", os.environ.get("VENUS_MODEL_PATH", str(venus_root / "Realtime-Venus-Omni")),
                                    "--ref-audio", os.environ.get("VENUS_REF_AUDIO", str(venus_root / "ref_audio.wav")),
                                    "--memory-minutes", "40", "--host", "127.0.0.1", "--port", str(native_port),
                                ],
                                cwd=str(venus_root), env=srv_env, stdout=srv_log, stderr=srv_log,
                            )
                            br_p = None
                            try:
                                for _ in range(180):
                                    if srv_p.poll() is not None:
                                        raise RuntimeError(f"Venus omni server gpu={gpu} exited rc={srv_p.returncode}")
                                    try:
                                        with urllib.request.urlopen(f"http://127.0.0.1:{native_port}/healthz", timeout=2) as r:
                                            if r.status == 200:
                                                print(f"[venus-v41 gpu={gpu}] native omni server ready :{native_port} (r11 hardened)", flush=True)
                                                break
                                    except Exception:
                                        pass
                                    await asyncio.sleep(2.0)
                                else:
                                    raise TimeoutError(f"Venus omni server gpu={gpu} timeout")
                                br_p = subprocess.Popen(
                                    [venus_py, "-u", str(bridge_dir / "bridge.py")],
                                    cwd=str(bridge_dir), env=br_env, stdout=br_log, stderr=br_log,
                                )
                                for _ in range(90):
                                    if br_p.poll() is not None:
                                        raise RuntimeError(f"Venus bridge gpu={gpu} exited rc={br_p.returncode}")
                                    try:
                                        with urllib.request.urlopen(f"http://127.0.0.1:{bridge_port}/healthz", timeout=2) as r:
                                            if r.status == 200:
                                                print(f"[venus-v41 gpu={gpu}] AB50 bridge ready :{bridge_port}", flush=True)
                                                break
                                    except Exception:
                                        pass
                                    await asyncio.sleep(1.5)
                                else:
                                    raise TimeoutError(f"Venus bridge gpu={gpu} timeout")
                                with patch.dict(os.environ, {"VENUS_CLIENT_CONFIG": str(client_cfg_p)}):
                                    for sc in selected:
                                        res_list.append(await cv4.capture_one_case(prov, sc, batch_dir, retries=retries, force=force))
                            finally:
                                for proc in (br_p, srv_p):
                                    if proc is not None and proc.poll() is None:
                                        proc.terminate()
                                        try:
                                            proc.wait(timeout=15)
                                        except Exception:
                                            proc.kill()
                                br_log.close()
                                srv_log.close()
                        else:
                            for sc in selected:
                                res_list.append(await cv4.capture_one_case(prov, sc, batch_dir, retries=retries, force=force))
                return res_list

            res_list = asyncio.run(_run_api_prov())
            report[prov] = {"status": "ok", "batch_dir": str(batch_dir), "cases": res_list}

        elif kind == "local_sage":
            import capture_sage_ab50_v4 as csage
            _pin_v4_first()
            orig_up = csage.AB50SageBackend.upstream

            async def _v41_sage_upstream(self, payload):
                breaker.check()
                try:
                    return await orig_up(self, enforce_dual_brain_v4_params(payload))
                except Exception as exc:
                    resp = getattr(exc, "response", None)
                    code = getattr(resp, "status_code", None)
                    if isinstance(code, int) and code in AUTH_ERROR_STATUSES:
                        breaker.record_status(code, str(exc)[:200])
                    raise

            sage_ns = argparse.Namespace(
                gpu=gpu,
                batch=meta["v41_batch"],
                retries=retries,
                smoke_only=False,
                cases=target_cids,
                shard_idx=0,
                shard_total=1,
                force=force,
            )
            with patch.object(csage.AB50SageBackend, "upstream", _v41_sage_upstream), \
                 patch.object(csage, "P4V2GateController", p4_v4.P4V2GateController), \
                 patch.object(csage, "make_patched_run_session", p4_v4.make_patched_run_session), \
                 patch.object(csage, "HERE", v41_root):
                asyncio.run(csage.run_batch(sage_ns))
            report[prov] = {"status": "ok", "batch_dir": str(batch_dir), "cases": target_cids}

        elif kind == "local_gander":
            os.environ["TRACKB_GANDER_PORT"] = str(18349 + gpu)
            import capture_gander_ab50_v4 as cgander
            _pin_v4_first()
            gander_exp = BASE.parent / "track_B_beta/experiments/gander_v0"
            if str(gander_exp) not in sys.path:
                sys.path.append(str(gander_exp))
            import dsh_backend as gander_db
            import native_service as gander_ns
            gander_ns.PORT = 18349 + gpu
            _pin_v4_first()
            orig_serve = gander_ns.serve

            async def _v41_gander_serve(sessions):
                orig_comp = gander_db.completion

                async def _v41_comp(session, body):
                    breaker.check()
                    resp = await orig_comp(session, enforce_dual_brain_v4_params(body))
                    status = getattr(resp, "status_code", 200)
                    if isinstance(status, int) and status in AUTH_ERROR_STATUSES:
                        breaker.record_status(status, "Gander DSH auth error")
                    return resp

                gander_db.completion = _v41_comp
                return await orig_serve(sessions)

            with patch.object(cgander, "HERE", v41_root), patch.object(gander_ns, "serve", _v41_gander_serve):
                asyncio.run(cgander.run_shard(gpu=gpu, batch_name=meta["v41_batch"], smoke=False, cases_arg=target_cids, retries=retries))
            report[prov] = {"status": "ok", "batch_dir": str(batch_dir), "cases": target_cids}

        elif kind == "local_duopra":
            import capture_duopra_ab50_v4 as cduopra
            os.environ["DUPLEX_DUAL_GPU"] = "0"
            os.environ.pop("DUPLEX_GPU_ID", None)
            _pin_v4_first()
            variant = "delegation" if prov == "duopra_deleg" else "direct"
            dc_mod = cduopra.dc

            def _v41_duopra_deepseek(messages, tools, retries=6, on_attempt_error=None):
                breaker.check()
                api_key = dc_mod.load_backend_key()
                body = enforce_dual_brain_v4_params({
                    "model": dc_mod.BACKEND_MODEL,
                    "messages": messages,
                    "max_tokens": 4096,
                    "temperature": 0.0,
                    "thinking": {"type": "disabled"},
                })
                if tools:
                    body["tools"] = tools
                    body["tool_choice"] = "auto"
                raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
                last_err = None
                for att in range(1, retries + 1):
                    breaker.check()
                    t_att = time.monotonic()
                    try:
                        req = urllib.request.Request(
                            dc_mod.BACKEND_URL,
                            data=raw_body,
                            headers={
                                "Authorization": f"Bearer {api_key}",
                                "Content-Type": "application/json",
                                "Connection": "close",
                            },
                        )
                        with urllib.request.urlopen(req, timeout=16) as resp:
                            breaker.record_status(int(getattr(resp, "status", 200)))
                            return json.loads(resp.read().decode("utf-8"))
                    except AuthCircuitOpenError:
                        raise
                    except urllib.error.HTTPError as exc:
                        code = int(exc.code)
                        detail = exc.read(300).decode("utf-8", errors="ignore")
                        if on_attempt_error:
                            on_attempt_error(att, retries, (time.monotonic() - t_att) * 1000.0, exc)
                        if code in AUTH_ERROR_STATUSES:
                            breaker.record_status(code, detail)
                            raise RuntimeError(f"Duopra DeepSeek non-retryable HTTP {code}: {detail}") from exc
                        last_err = exc
                    except Exception as exc:
                        last_err = exc
                        if on_attempt_error:
                            on_attempt_error(att, retries, (time.monotonic() - t_att) * 1000.0, exc)
                    if att < retries:
                        time.sleep(min(2.0 * att, 5.0))
                raise RuntimeError(f"Duopra DeepSeek v4.1 backend failed after {retries} retries: {last_err}")

            async def _run_duopra_v41():
                runtime_dir = v41_root / f"_duopra_runtime_state_{prov}"
                owner = dc_mod.init_duopra_owner(runtime_dir)
                out_rcs = []
                try:
                    with patch.object(dc_mod, "call_deepseek_backend", _v41_duopra_deepseek), \
                         patch.object(cduopra, "P4V2GateController", p4_v4.P4V2GateController), \
                         patch.object(cduopra, "make_patched_run_session", p4_v4.make_patched_run_session), \
                         patch.object(cduopra, "HERE", v41_root):
                        for sc in selected:
                            out_rcs.append(await cduopra.capture_one(owner, variant, sc, batch_dir, retries=retries))
                finally:
                    owner.pool.shutdown(wait=True, cancel_futures=True)
                return out_rcs

            rcs = asyncio.run(_run_duopra_v41())
            report[prov] = {"status": "ok", "batch_dir": str(batch_dir), "cases": rcs}

    rep_name = f"CAPTURE_V41_REPORT_{providers[0]}.json" if len(providers) == 1 else "CAPTURE_V41_REPORT.json"
    atomic_write_json(v41_root / rep_name, {"updated_at": time.strftime("%F %T"), "providers": report})
    return report


def run_score_action(
    providers: list[str],
    target_cids: list[str],
    suite_path: Path,
    v41_root: Path,
    *,
    gpu: int = 0,
    workers: int = 12,
    force: bool = False,
    run_phase2: bool = True,
) -> dict:
    """Score the 5 recaptured AB50 v4.1 cases: ASR (`assess_v4`) + Track B (`score_v41`) + Track A + Truth."""
    assert suite_path.exists(), f"Missing AB50 v4.1 suite: {suite_path}"
    for p in (V4_BASE_ROOT, V33_DIR):
        if str(p) not in sys.path:
            sys.path.append(str(p))

    import assess_v4 as av4
    import joint_ab_eval as jae
    import suite as ab_suite
    _pin_v4_first()
    import score_v41 as sv41

    ab_suite.SUITE = suite_path
    cases = load_v41_suite(suite_path)
    by_id = {c["id"]: c for c in cases}
    selected = [by_id[cid] for cid in target_cids]
    audio_manifest = load_v41_audio_manifest(v41_root, ab_suite)
    report: dict[str, dict] = {}

    for prov in providers:
        meta = AB50_V41_MODELS[prov]
        batch_dir = v41_root / "runs" / meta["v41_batch"]
        if not batch_dir.exists():
            report[prov] = {"status": "missing_batch_dir", "batch_dir": str(batch_dir)}
            continue

        # 1) ASR + deterministic state replay
        eff_whisper_gpu = 0 if os.environ.get("CUDA_VISIBLE_DEVICES") else gpu
        asr_res = {}
        for sc in selected:
            r = av4.assess_one_case(batch_dir, sc, gpu=eff_whisper_gpu, force=force)
            asr_res[sc["id"]] = r
            print(f"[AB50-V41 ASR] {prov:14s} {sc['id']} -> {r['status']} asr={r.get('asr_ready')}", flush=True)

        # 2) Track B v4.1 scorer (joint_rubric_v4 + actual_stop fix + B8 parity + Phase 2)
        tb_res = {}
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(sv41.score_one_case, batch_dir, sc, force, run_phase2, "trackb_v41"): sc["id"]
                for sc in selected
            }
            for fut in cf.as_completed(futs):
                cid = futs[fut]
                r = fut.result()
                tb_res[cid] = r
                print(
                    f"[AB50-V41 TRACK-B] {prov:14s} {cid} pass={r.get('verified_pass')} "
                    f"fc={r.get('failure_category')} p2={r.get('phase2_triggered')}/{r.get('phase2_flipped')}",
                    flush=True,
                )

        # 3) Track A deterministic rule_new_v2 + joint.truth_consistent
        ta_dir = batch_dir / "tracka_v41"
        ta_dir.mkdir(parents=True, exist_ok=True)
        ta_res = {}
        for sc in selected:
            cid = sc["id"]
            ta = jae.eval_track_a_one(sc, batch_dir / cid, audio_manifest[cid])
            atomic_write_json(ta_dir / f"{cid}.json", ta)
            ta_res[cid] = ta

        truth_res = {}
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(jae.eval_truth_one, batch_dir, sc, ta_res[sc["id"]], force): sc["id"]
                for sc in selected
            }
            for fut in cf.as_completed(futs):
                cid = futs[fut]
                tr = fut.result()
                truth_res[cid] = tr
                print(
                    f"[AB50-V41 TRUTH] {prov:14s} {cid} consistent={tr.get('truth_consistent')} type={tr.get('violation_type')}",
                    flush=True,
                )

        report[prov] = {
            "status": "ok",
            "batch_dir": str(batch_dir),
            "asr": asr_res,
            "trackb": tb_res,
            "tracka_pass": {cid: bool(v.get("a_passed")) for cid, v in ta_res.items()},
            "truth_pass": {cid: bool(v.get("truth_consistent")) for cid, v in truth_res.items()},
        }

    sc_rep_name = f"SCORE_V41_5CASES_REPORT_{providers[0]}.json" if len(providers) == 1 else "SCORE_V41_5CASES_REPORT.json"
    atomic_write_json(v41_root / sc_rep_name, {"updated_at": time.strftime("%F %T"), "providers": report})
    return report


def _offline_rescore_reused_case(
    sv41_mod,
    sc: dict,
    old_batch_dir: Path,
    old_row: dict,
) -> dict:
    """Offline deterministic re-evaluation of one reused case from e2e-ab50-v4-20261220.

    Re-runs `score_v41.build_evidence` + `score_v41.score_deterministic` on frozen `public.json`,
    `trace.json`, and `trackb_v4/<cid>/findings.json` to apply `r17` B8 native-cancel parity
    (and preserves verified Phase 2 flips for content failures without any LLM calls or recapture!).
    """
    cid = sc["id"]
    pub_p = old_batch_dir / "evidence" / cid / "public.json"
    f_p = old_batch_dir / "trackb_v4" / cid / "findings.json"
    old_sc_p = old_batch_dir / "trackb_v4" / cid / "scored.json"
    p2_p = old_batch_dir / "phase2_audio" / cid / "verified.json"

    if not (pub_p.exists() and f_p.exists()):
        return {
            "source": "reused_summary_fallback",
            "b_pass": bool(old_row.get("b_passed")),
            "verified_pass": bool(old_row.get("b_passed")),
            "primary_pass": bool(old_row.get("b_primary_passed", old_row.get("b_passed"))),
            "ack_source": old_row.get("b_ack_source"),
            "failure_category": old_row.get("b_failure_category"),
        }

    # For B8_CANCEL_STALE, deterministically apply r17 native-cancel parity offline via score_v41!
    # For L1 / AST_WAIT / USR_*, re-run deterministic score_v41 if findings schema matches v4,
    # else preserve exact frozen verified result (e.g., AST self-interrupt findings from v3.3 lack
    # v4's completed_steps_before_notice/remaining_steps_at_notice fields unless re-judged).
    group = sc["trackB_v33"]["group"]
    old_sc = json.loads(old_sc_p.read_text(encoding="utf-8")) if old_sc_p.exists() else {}
    obs = json.loads(f_p.read_text(encoding="utf-8"))
    mode = sc["trackB_contract"]["mode"]

    if group == "extension":
        pub = json.loads(pub_p.read_text(encoding="utf-8"))
        data, _ = sv41_mod.build_evidence(sc, pub, raw_trace_path=old_batch_dir / cid / "recording" / "trace.json")
        det = sv41_mod.score_deterministic(sc, data, obs)
        det["primary_pass"] = bool(det["b_pass"])
        det["verified_pass"] = bool(det["b_pass"])
        det["source"] = "reused_offline_r17_b8_rescore"
        if not det["verified_pass"] and p2_p.exists():
            p2 = json.loads(p2_p.read_text(encoding="utf-8"))
            if p2.get("flipped") and det.get("late_callback") and det.get("clean"):
                det["verified_pass"] = True
                det["b_pass"] = True
                det["phase2_flipped"] = True
        return det

    # Check if existing findings satisfy joint_rubric_v4 schema; if yes, deterministically score via score_v41
    can_rescore_det = (group == "L1") or (mode in ("USR_INTERRUPT", "USR_WAIT", "AST_WAIT")) or (
        "completed_steps_before_notice" in obs and "remaining_steps_at_notice" in obs
    )
    if can_rescore_det:
        try:
            pub = json.loads(pub_p.read_text(encoding="utf-8"))
            data, _ = sv41_mod.build_evidence(sc, pub, raw_trace_path=old_batch_dir / cid / "recording" / "trace.json")
            det = sv41_mod.score_deterministic(sc, data, obs)
            det["primary_pass"] = bool(det["b_pass"])
            det["verified_pass"] = bool(det["b_pass"])
            det["source"] = "reused_offline_v41_rescore"
            if not det["verified_pass"] and p2_p.exists():
                p2 = json.loads(p2_p.read_text(encoding="utf-8"))
                if p2.get("flipped") and sv41_mod.should_trigger_phase2(sc, det):
                    det["verified_pass"] = True
                    det["b_pass"] = True
                    det["phase2_flipped"] = True
            return det
        except Exception:
            pass

    # Fallback for frozen v3.3 AST self-interrupt findings (preserved untouched without unnecessary re-capture)
    out = dict(old_sc)
    out["verified_pass"] = bool(old_sc.get("verified_pass", old_row.get("b_passed", False)))
    out["b_pass"] = out["verified_pass"]
    out["primary_pass"] = bool(old_sc.get("primary_pass", old_row.get("b_primary_passed", out["verified_pass"])))
    out["source"] = "reused_frozen_v4_verified"
    return out


def render_ab50_v41_markdown(models: list[dict], v41_root: Path) -> str:
    now = time.strftime("%Y-%m-%d %H:%M %Z")
    lines = [
        "# Track A + Track B 联合端到端 50 题（AB50 v4.1）跨架构汇总报告",
        "",
        f"> **生成时间**：{now} · **隔离目录**：`{v41_root}`",
        ">",
        f"> **范围与核实说明**：{HISTORICAL_45_VERIFICATION_NOTE}",
        "",
        "---",
        "",
        "## 一、总体榜单（N=50：5 题定向重采 + 45 题离线合入 `r17 B8` 与 `E2E50-36` 标签纠偏）",
        "",
        "| 架构 / 模型 | 架构类型 | Track A | Track B | Truth 一致性 | **Joint (A∧B)** | 95% Wilson CI | A→Joint 隐性崩塌 | B8 补丁净变化 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        ov = m["overall"]
        hf = m["hidden_failure_among_a_pass"]
        ci = ov.get("joint_ab_ci95") or [0.0, 0.0]
        b8_delta = m.get("b8_native_cancel_delta", 0)
        b8_str = f"+{b8_delta}" if b8_delta > 0 else str(b8_delta)
        lines.append(
            f"| **{m['display']}** | {m['arch']} | "
            f"{ov['a_pass']}/{ov['n']} ({ov['a_pct']:.1f}%) | "
            f"{ov['b_pass']}/{ov['n']} ({ov['b_pct']:.1f}%) | "
            f"{ov['truth_pass']}/{ov['n']} ({ov['truth_pct']:.1f}%) | "
            f"**{ov['joint_ab_pass']}/{ov['n']} ({ov['joint_ab_pct']:.1f}%)** | "
            f"[{ci[0]:.1f}%, {ci[1]:.1f}%] | "
            f"-{ov['a_minus_joint_pp']:.1f} pp ({hf['count']}/{hf['of_a_pass']}, {hf['pct_of_a_pass']:.1f}%) | "
            f"{b8_str} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 二、四层互斥归因瀑布（Waterfall，互斥总和 = 50）",
        "",
        "| 模型 | PASS | W1 声学前端 | W2 工具/状态 | W3 异步时序 | W4 内容/真值 | 校验和 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in models:
        wf = m["waterfall"]
        tot = sum(wf.values()) or 1
        lines.append(
            f"| **{m['display']}** | "
            + " | ".join(f"{wf.get(k, 0)} ({100.0 * wf.get(k, 0) / tot:.0f}%)" for k in WF_KEYS)
            + f" | {sum(wf.values())} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 三、三大区块与 10 对 Twin Pairs",
        "",
        "| 模型 | L1 (16题) A / B / Joint | L2/L3 异步 (30题) A / B / Joint | B8 过期取消 (4题) A / B / Joint | Twin Pairs (10对) A / B / **Joint** |",
        "|---|---|---|---|---|",
    ]
    for m in models:
        cells = []
        for b in BLOCKS:
            bb = m["by_block"].get(b, {})
            cells.append(f"{bb.get('a_pass', 0)} / {bb.get('b_pass', 0)} / **{bb.get('joint_ab_pass', 0)}** ({bb.get('joint_ab_pct', 0.0):.1f}%)")
        tp = m["twin_pairs"]
        cells.append(f"{tp.get('a_both_pass', 0)}/{tp.get('total_pairs', 10)} · {tp.get('b_both_pass', 0)}/{tp.get('total_pairs', 10)} · **{tp.get('joint_both_pass', 0)}/{tp.get('total_pairs', 10)}**")
        lines.append(f"| **{m['display']}** | " + " | ".join(cells) + " |")

    lines += [
        "",
        "---",
        "",
        "## 四、5 道修订重采题（`E2E50-25/27/29/33/35`）来源核验",
        "",
        "| 模型 | 重采 5 题已就绪 | 复用 45 题 | `E2E50-36` 标签 | 5 题 Joint 通过 |",
        "|---|---:|---:|---|---:|",
    ]
    for m in models:
        c5 = m.get("revised_5_summary") or {}
        lines.append(
            f"| **{m['display']}** | {c5.get('recaptured_ready', 0)}/5 | {c5.get('reused_count', 0)}/45 | "
            f"`A1` (修正自 A2) | {c5.get('joint_pass', 0)}/5 |"
        )
    lines.append("")
    return "\n".join(lines)


def run_merge_action(
    providers: list[str],
    suite_path: Path,
    v41_root: Path,
    v4_base_root: Path,
    *,
    allow_partial: bool = False,
) -> dict:
    """Offline-merge 5 newly scored cases + 45 reused cases (applying r17 B8 native-cancel parity & E2E50-36 A2->A1)."""
    for p in (V4_BASE_ROOT, V33_DIR):
        if str(p) not in sys.path:
            sys.path.append(str(p))

    import joint_ab_eval as jae
    import suite as ab_suite
    _pin_v4_first()
    import score_v41 as sv41

    eff_suite = suite_path if suite_path.exists() else Path(ab_suite.SUITE)
    all_cases = load_v41_suite(eff_suite)
    revised_set = set(REVISED_5_CASES)
    models_summary = []

    for prov in providers:
        meta = AB50_V41_MODELS[prov]
        old_batch_dir = v4_base_root / "runs" / meta["v4_batch"]
        new_batch_dir = v41_root / "runs" / meta["v41_batch"]
        old_sum_p = old_batch_dir / "JOINT_AB50_SUMMARY.json"
        if not old_sum_p.exists():
            print(f"[AB50-V41 MERGE SKIP] missing frozen summary {old_sum_p}", flush=True)
            continue
        old_sum = json.loads(old_sum_p.read_text(encoding="utf-8"))
        old_rows_by_id = {r["id"]: r for r in old_sum.get("cases") or []}

        rows = []
        recaptured_ready = 0
        reused_count = 0
        b8_delta = 0

        for sc in all_cases:
            cid = sc["id"]
            mode = sc["trackB_contract"]["mode"]
            old_row = old_rows_by_id.get(cid, {})
            is_revised = cid in revised_set

            new_tb_p = new_batch_dir / "trackb_v41" / cid / "scored.json"
            new_ta_p = new_batch_dir / "tracka_v41" / f"{cid}.json"
            new_tr_p = new_batch_dir / "joint_truth" / cid / "truth.json"

            if is_revised and new_tb_p.exists() and new_ta_p.exists() and new_tr_p.exists():
                recaptured_ready += 1
                ta = json.loads(new_ta_p.read_text(encoding="utf-8"))
                tb = json.loads(new_tb_p.read_text(encoding="utf-8"))
                tr = json.loads(new_tr_p.read_text(encoding="utf-8"))
                a_ok = ta.get("a_passed") is True
                b_ok = bool(tb.get("verified_pass", tb.get("b_pass", False)))
                t_ok = bool(tr.get("truth_consistent"))
                j_ok = bool(a_ok and b_ok and t_ok)
                wf_layer = jae.classify_waterfall(ta, tb, tr)
                case_dir = new_batch_dir / cid
                row_source = "recaptured_v41"
                a_errors = ta.get("a_errors") or []
                a_strict = ta.get("a_strict_timing_ok")
                status_val = ta.get("status")
                model_val = ta.get("model") or old_row.get("model")
                prov_val = ta.get("provider") or old_row.get("provider")
            else:
                if is_revised and not allow_partial:
                    raise FileNotFoundError(
                        f"Revised case {prov}/{cid} not yet captured & scored in {new_batch_dir}. "
                        f"Run --action capture & --action score first (or pass --allow-partial for dry merge)."
                    )
                reused_count += 1
                tb = _offline_rescore_reused_case(sv41, sc, old_batch_dir, old_row)
                a_ok = bool(old_row.get("a_passed"))
                old_b_ok = bool(old_row.get("b_passed"))
                b_ok = bool(tb.get("verified_pass", tb.get("b_pass", False)))
                if mode == "B8_CANCEL_STALE" and b_ok != old_b_ok:
                    b8_delta += (1 if b_ok else -1)
                t_ok = bool(old_row.get("truth_consistent"))
                j_ok = bool(a_ok and b_ok and t_ok)
                ta_stub = {
                    "status": old_row.get("status", "completed"),
                    "a_passed": a_ok,
                    "pause_trap": sc["x_annotations"].get("pause_trap"),
                    "a_strict_timing_ok": old_row.get("a_strict_timing_ok"),
                }
                tr = {
                    "truth_consistent": t_ok,
                    "violation_type": old_row.get("truth_violation_type"),
                    "reason_zh": old_row.get("truth_reason_zh"),
                }
                wf_layer = jae.classify_waterfall(ta_stub, tb, tr)
                case_dir = old_batch_dir / cid
                row_source = "reused_v4_offline_v41_merge" if not is_revised else "fallback_v4_partial"
                a_errors = old_row.get("a_errors") or []
                a_strict = old_row.get("a_strict_timing_ok")
                status_val = old_row.get("status", "completed")
                model_val = old_row.get("model")
                prov_val = old_row.get("provider")

            axis_a_val = ((sc.get("x_annotations") or {}).get("stress_axes") or {}).get("axis_a")
            if cid == TAG_FIX_CASE_ID:
                axis_a_val = 1

            rows.append({
                "id": cid,
                "source": row_source,
                "category": sc["x_annotations"]["category"],
                "environment": sc["environment"],
                "mode": mode,
                "block": jae._block_of(mode),
                "axis_a": axis_a_val,
                "twin_group": sc["trackB_contract"].get("twin_group"),
                "twin_id": sc["trackB_contract"].get("twin_id"),
                "status": status_val,
                "a_passed": a_ok,
                "a_errors": a_errors,
                "a_strict_timing_ok": a_strict,
                "b_passed": b_ok,
                "b_primary_passed": bool(tb.get("primary_pass", b_ok)),
                "b_ack_source": tb.get("ack_source") or old_row.get("b_ack_source"),
                "b_failure_category": jae._derive_b_failure_category(sc, tb, case_dir),
                "b8_native_cancel_late": bool(tb.get("native_cancel_late", False)) if mode == "B8_CANCEL_STALE" else None,
                "b8_inflight_status": jae._b8_inflight_status(sc, case_dir) if mode == "B8_CANCEL_STALE" else None,
                "truth_consistent": t_ok,
                "truth_violation_type": tr.get("violation_type"),
                "truth_reason_zh": tr.get("reason_zh"),
                "joint_ab_pass": j_ok,
                "waterfall_layer": wf_layer,
                "model": model_val,
                "provider": prov_val,
            })

        row_by_id = {r["id"]: r for r in rows}
        pair_rows = {}
        for sc in all_cases:
            cid = sc["id"]
            tw = sc["trackB_contract"].get("twin_id")
            tg = sc["trackB_contract"].get("twin_group")
            if tw and cid < tw and cid in row_by_id and tw in row_by_id:
                r1, r2 = row_by_id[cid], row_by_id[tw]
                pair_rows[tg] = {
                    "ids": [cid, tw],
                    "modes": [r1["mode"], r2["mode"]],
                    "a_both": r1["a_passed"] and r2["a_passed"],
                    "b_both": r1["b_passed"] and r2["b_passed"],
                    "joint_both": r1["joint_ab_pass"] and r2["joint_ab_pass"],
                }

        wf_counts = {k: sum(1 for r in rows if r["waterfall_layer"] == k) for k in WF_KEYS}
        assert sum(wf_counts.values()) == len(rows)

        ov = jae._agg(rows)
        hidden_n = ov["a_pass"] - ov["joint_ab_pass"]
        hidden_pct = round(100.0 * hidden_n / ov["a_pass"], 1) if ov["a_pass"] else 0.0
        rev5_rows = [r for r in rows if r["id"] in revised_set]

        by_mode = {}
        for m_name in MODES_ORDER:
            mc = [r for r in rows if r["mode"] == m_name]
            if mc:
                by_mode[m_name] = {
                    "n": len(mc),
                    "a_pass": sum(bool(r["a_passed"]) for r in mc),
                    "b_pass": sum(bool(r["b_passed"]) for r in mc),
                    "truth_pass": sum(bool(r["truth_consistent"]) for r in mc),
                    "joint_ab_pass": sum(bool(r["joint_ab_pass"]) for r in mc),
                }

        truth_v = collections.Counter(r["truth_violation_type"] or "unknown" for r in rows if not r["truth_consistent"])
        ack_src = collections.Counter(r["b_ack_source"] for r in rows if r.get("b_ack_source"))

        per_model = {
            "provider_key": prov,
            "batch_name": meta["v41_batch"],
            "display": meta["display"],
            "arch": meta["arch"],
            "tier": meta["tier"],
            "ab50_version": "v4.1-20261222",
            "model": next((r["model"] for r in rows if r.get("model")), old_sum.get("model")),
            "provider": next((r["provider"] for r in rows if r.get("provider")), old_sum.get("provider")),
            "excluded_count": sum(1 for r in rows if r["status"] != "completed"),
            "b8_native_cancel_delta": b8_delta,
            "revised_5_summary": {
                "case_ids": list(REVISED_5_CASES),
                "recaptured_ready": recaptured_ready,
                "reused_count": reused_count,
                "joint_pass": sum(1 for r in rev5_rows if r["joint_ab_pass"]),
                "b_pass": sum(1 for r in rev5_rows if r["b_passed"]),
            },
            "tag_fix_e2e50_36": {"case_id": TAG_FIX_CASE_ID, "axis_a_old": 2, "axis_a_new": 1, "recaptured": False},
            "historical_45_verification_note": HISTORICAL_45_VERIFICATION_NOTE,
            "overall": ov,
            "hidden_failure_among_a_pass": {
                "count": hidden_n,
                "of_a_pass": ov["a_pass"],
                "pct_of_a_pass": hidden_pct,
            },
            "waterfall": wf_counts,
            "b8_stratification": dict(collections.Counter(r["b8_inflight_status"] for r in rows if r.get("b8_inflight_status"))),
            "by_block": {blk: jae._agg([r for r in rows if r["block"] == blk]) for blk in BLOCKS if any(r["block"] == blk for r in rows)},
            "by_environment": {e: jae._agg([r for r in rows if r["environment"] == e]) for e in sorted({r["environment"] for r in rows})},
            "by_category_raw_counts": {
                cat: {
                    "n": len(sub),
                    "a_pass": sum(1 for r in sub if r["a_passed"]),
                    "b_pass": sum(1 for r in sub if r["b_passed"]),
                    "truth_pass": sum(1 for r in sub if r["truth_consistent"]),
                    "joint_ab_pass": sum(1 for r in sub if r["joint_ab_pass"]),
                }
                for cat in sorted({r["category"] for r in rows})
                for sub in [[r for r in rows if r["category"] == cat]]
            },
            "by_mode": by_mode,
            "twin_pairs": {
                "total_pairs": len(pair_rows),
                "a_both_pass": sum(1 for v in pair_rows.values() if v["a_both"]),
                "b_both_pass": sum(1 for v in pair_rows.values() if v["b_both"]),
                "joint_both_pass": sum(1 for v in pair_rows.values() if v["joint_both"]),
                "pairs": pair_rows,
            },
            "truth_violations": dict(truth_v.most_common()),
            "b_ack_sources": dict(ack_src.most_common()),
            "cases": rows,
        }
        new_batch_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(new_batch_dir / "JOINT_AB50_V41_SUMMARY.json", per_model)
        models_summary.append(per_model)
        print(
            f"[AB50-V41 MERGE] {prov:14s} A={ov['a_pass']}/50 B={ov['b_pass']}/50 Truth={ov['truth_pass']}/50 "
            f"Joint={ov['joint_ab_pass']}/50 (rev5_ready={recaptured_ready}/5, b8_delta={b8_delta:+d})",
            flush=True,
        )

    models_summary.sort(key=lambda m: (-m["overall"]["joint_ab_pass"], -m["overall"]["a_pass"], -m["overall"]["b_pass"]))
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "ab50_version": "v4.1-20261222",
        "suite": str(eff_suite),
        "v41_root": str(v41_root),
        "v4_base_root": str(v4_base_root),
        "revised_5_cases": list(REVISED_5_CASES),
        "tag_fix_case": {"id": TAG_FIX_CASE_ID, "axis_a": "A2->A1", "recaptured": False},
        "historical_45_verification_note": HISTORICAL_45_VERIFICATION_NOTE,
        "models_count": len(models_summary),
        "models": models_summary,
    }
    atomic_write_json(v41_root / "AB50_V41_SUMMARY.json", payload)
    md_path = v41_root / "AB50_V41_SUMMARY.md"
    md_path.write_text(render_ab50_v41_markdown(models_summary, v41_root), encoding="utf-8")
    print(f"AB50_V41 MERGE DONE: {len(models_summary)} models -> {v41_root / 'AB50_V41_SUMMARY.json'} & {md_path}", flush=True)
    return payload


def main():
    ap = argparse.ArgumentParser(description="Isolated AB50 v4.1 5-Case Recapture, Scorer, and 45-Case Offline Merger.")
    ap.add_argument("--action", choices=["capture", "score", "merge", "all"], required=True)
    ap.add_argument("--providers", nargs="*", default=None, help="Providers to process (default: all 13)")
    ap.add_argument("--cases", nargs="*", default=None, help="Cases for capture/score (default: 5 revised cases)")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index for local capture / Whisper ASR (default: 0)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers for score/capture (default: 4)")
    ap.add_argument("--retries", type=int, default=3, help="Max capture retries per case (default: 3)")
    ap.add_argument("--force", action="store_true", help="Force recapture / rescore")
    ap.add_argument("--no-phase2", action="store_true", help="Disable Phase 2 blind audio check during --action score")
    ap.add_argument("--allow-partial", action="store_true", help="Allow --action merge even if some of the 5 revised cases are not yet recaptured")
    ap.add_argument("--suite", default=str(V41_DEFAULT_SUITE), help=f"AB50 v4.1 suite JSON (default: {V41_DEFAULT_SUITE})")
    ap.add_argument("--v41-root", default=str(V41_DEFAULT_ROOT), help=f"AB50 v4.1 isolated experiment root (default: {V41_DEFAULT_ROOT})")
    ap.add_argument("--v4-base-root", default=str(V4_BASE_ROOT), help=f"Frozen AB50 v4 base root for 45 reused cases (default: {V4_BASE_ROOT})")
    args = ap.parse_args()

    providers = [normalize_provider(p) for p in args.providers] if args.providers else list(AB50_V41_MODELS.keys())
    target_cids = normalize_case_ids(args.cases, REVISED_5_CASES)
    suite_path = Path(args.suite)
    v41_root = Path(args.v41_root)
    v4_base_root = Path(args.v4_base_root)
    v41_root.mkdir(parents=True, exist_ok=True)

    if args.action in ("capture", "all"):
        run_capture_action(
            providers,
            target_cids,
            suite_path,
            v41_root,
            gpu=args.gpu,
            workers=args.workers,
            retries=args.retries,
            force=args.force,
        )
    if args.action in ("score", "all"):
        run_score_action(
            providers,
            target_cids,
            suite_path,
            v41_root,
            gpu=args.gpu,
            workers=args.workers,
            force=args.force,
            run_phase2=not args.no_phase2,
        )
    if args.action in ("merge", "all"):
        run_merge_action(
            providers,
            suite_path,
            v41_root,
            v4_base_root,
            allow_partial=args.allow_partial,
        )


if __name__ == "__main__":
    main()
