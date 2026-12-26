"""A single-flight prefix ASR process with a fresh pipe after any broken exchange."""
import asyncio
import base64
import json
import os
import tempfile
import time
from pathlib import Path

from .reactive_inputs_v12 import ASR_PYTHON

DEFAULT_START_TIMEOUT_S = 180.0


def _read_stderr_tail(fh, limit: int = 600) -> str:
    if fh is None:
        return ""
    try:
        fh.flush()
        fh.seek(0)
        raw = fh.read()
        text = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
        return text[-limit:] if len(text) > limit else text
    except Exception:
        return ""


class PrefixProcess:
    def __init__(self, language, *, command=None):
        self.language = language
        self.command = command or (ASR_PYTHON, '-B', '-m', 'trackb.cpu_prefix_worker')
        self.process = None
        self.starting = None
        self.ready = None
        self.generation = 0
        self.sequence = 0
        self.busy = False
        self.closed = False
        self.spare = None
        self.lifecycle = []

    async def _spawn(self):
        workspace = Path(__file__).resolve().parents[1]
        spawned=time.monotonic()
        start_timeout = float(os.environ.get("TRACKB_PREFIX_START_TIMEOUT_S", str(DEFAULT_START_TIMEOUT_S)))
        stderr_fh = tempfile.TemporaryFile()
        process = await asyncio.create_subprocess_exec(
            *self.command, cwd=workspace,
            env=dict(os.environ,TRACKB_LISTENER_LANGUAGE=self.language,PYTHONPATH=str(workspace)),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=stderr_fh)
        process._stderr_fh = stderr_fh
        try:
            try:
                line = await asyncio.wait_for(process.stdout.readline(), start_timeout)
            except asyncio.TimeoutError as exc:
                tail = _read_stderr_tail(stderr_fh)
                raise TimeoutError(
                    f"Prefix ASR worker ({self.language}) timed out after {start_timeout:.0f}s "
                    "(first-time Whisper model downloads can be slow; pre-cache faster-whisper-small/.en "
                    f"or raise TRACKB_PREFIX_START_TIMEOUT_S). stderr={tail!r}"
                ) from exc
            if not line:
                try:
                    await asyncio.wait_for(process.wait(), 2)
                except asyncio.TimeoutError:
                    pass
                tail = _read_stderr_tail(stderr_fh)
                raise RuntimeError(
                    f"Prefix ASR worker ({self.language}) exited before reporting readiness "
                    f"(rc={process.returncode}). stderr={tail!r}"
                )
            try:
                ready = json.loads(line)
            except json.JSONDecodeError as exc:
                tail = _read_stderr_tail(stderr_fh)
                raise RuntimeError(
                    f"Prefix ASR worker ({self.language}) emitted invalid readiness JSON: "
                    f"{line[:120]!r}; stderr={tail!r}"
                ) from exc
            if ready.get('ready') is not True:
                raise ValueError('Prefix ASR worker did not report readiness')
            ready.update(worker_pid=process.pid,spawn_to_ready_ms=(time.monotonic()-spawned)*1000)
            return process,ready
        except BaseException:
            await self._reap(process)
            raise

    def _activate(self, process, ready, reason):
        self.process,self.ready=process,ready
        self.generation+=1
        self.lifecycle.append(dict(ready,activation=reason,generation=self.generation))

    async def _start(self):
        self._activate(*await self._spawn(),reason='active')

    async def prime_spare(self):
        self.spare=await self._spawn()
        self.lifecycle.append(dict(self.spare[1],activation='standby_ready'))

    async def start(self):
        if self.closed:
            raise RuntimeError('Prefix ASR is closed')
        if self.process is not None and self.ready and self.process.returncode is None:
            return
        if self.starting is None:
            self.starting = asyncio.create_task(self._start())
            self.starting.add_done_callback(self._observe_start)
        await asyncio.shield(self.starting)

    def _observe_start(self, task):
        if self.starting is task:
            self.starting = None
        if not task.cancelled():
            task.exception()

    async def _stop_process(self):
        process, self.process = self.process, None
        self.ready = None
        await self._reap(process)

    @staticmethod
    async def _reap(process):
        if process is None:
            return
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
        await process.wait()
        fh = getattr(process, "_stderr_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
            process._stderr_fh = None

    async def recognize(self, pcm, *, timeout, audit, stamp):
        if self.busy or self.closed:
            raise RuntimeError('Prefix ASR is already occupied or closed')
        if not 0 < len(pcm) <= 8*16000*2 or len(pcm) % 2 or timeout <= 0:
            raise ValueError('Invalid or expired PCM prefix request')
        self.busy = True
        self.sequence += 1
        request_id = self.sequence
        audit.update(asr_request_id=request_id,asr_requested_ms=stamp())
        sent = False
        try:
            async with asyncio.timeout(timeout):
                await self.start()
                process = self.process
                audit.update(asr_generation=self.generation,asr_worker_pid=process.pid,
                             asr_model=self.ready.get('model'),asr_submitted_ms=stamp())
                request = dict(id=request_id,pcm=base64.b64encode(pcm).decode('ascii'))
                sent = True
                process.stdin.write((json.dumps(request)+'\n').encode())
                await process.stdin.drain()
                value = json.loads(await process.stdout.readline())
                if not isinstance(value, dict):
                    raise ValueError('Prefix ASR response is not an object')
                audit.update(asr_received_ms=stamp(),asr_response_id=value.get('id'))
                if type(value.get('id')) is not int or value['id']!=request_id:
                    raise ValueError('Prefix ASR response ID does not match request')
                return value
        except (TimeoutError, OSError, ValueError, asyncio.CancelledError) as exc:
            audit.update(asr_exchange_failure=type(exc).__name__,asr_failure_ms=stamp())
            if sent:
                await self._stop_process()
                audit.update(asr_worker_reaped_ms=stamp(),asr_pipe_discarded=True)
                if not self.closed:
                    if self.spare is not None:
                        self._activate(*self.spare,reason='warm_spare_after_error')
                        self.spare=None
                        audit.update(asr_replacement_generation=self.generation,asr_replacement_ready_ms=stamp())
                    else:
                        self.starting = asyncio.create_task(self._start())
                        self.starting.add_done_callback(self._observe_start)
            raise
        finally:
            self.busy = False

    async def close(self):
        self.closed = True
        if self.starting is not None:
            self.starting.cancel()
            await asyncio.gather(self.starting,return_exceptions=True)
        await self._stop_process()
        if self.spare is not None:
            await self._reap(self.spare[0])
            self.spare=None
