"""CPU/GPU resident Whisper alignment worker with venv CUDA preload & automatic CPU fallback."""
import argparse, concurrent.futures, ctypes, hashlib, json, multiprocessing, os, signal, socket, socketserver, sys, time
from pathlib import Path

_LOCAL_MODEL_DIR = Path(__file__).resolve().parents[4] / "models/faster-whisper-large-v3"
MODEL_PATH = os.environ.get("TRACKB_ASR_MODEL") or (str(_LOCAL_MODEL_DIR) if _LOCAL_MODEL_DIR.exists() else "large-v3")
MODEL = 'faster-whisper-large-v3'
RUN = Path(__file__).resolve().parents[3]
SOCKET = str(Path(os.environ.get('XDG_RUNTIME_DIR', '/run/user/'+str(os.getuid()))) / 'trackb-l23primary720-r5-asr.sock')
_model = None
_model_device = 'cpu'
_model_compute = 'int8'
_jobs = 0
_loaded_at = None

_CUDA_ERR_TOKENS = (
    'libcublas', 'libcudnn', 'cublas', 'cudnn', 'cuda',
    'no cuda-capable device', 'driver version is insufficient',
)


def is_cuda_runtime_error(exc: BaseException) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in msg for tok in _CUDA_ERR_TOKENS)


def preload_venv_cuda_libs() -> list[str]:
    """Best-effort preload of pip-installed nvidia-cublas-cu12 / nvidia-cudnn-cu12 shared libs."""
    loaded = []
    rel_libs = (
        "cublas/lib/libcublasLt.so.12",
        "cublas/lib/libcublas.so.12",
        "cudnn/lib/libcudnn.so.9",
        "cudnn/lib/libcudnn_ops.so.9",
        "cudnn/lib/libcudnn_cnn.so.9",
    )
    roots = []
    for sp in sys.path:
        if not sp:
            continue
        cand = Path(sp) / "nvidia"
        if cand.is_dir() and cand not in roots:
            roots.append(cand)
    for root in roots:
        for rel in rel_libs:
            p = root / rel
            if p.is_file():
                try:
                    ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
                    loaded.append(str(p))
                except OSError:
                    pass
    return loaded


def use_local_files_only(model_path=MODEL_PATH):
    flag = os.environ.get("TRACKB_ASR_LOCAL_ONLY", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    return Path(str(model_path)).exists()


def _smoke_test_whisper_model(model) -> None:
    """Trigger lazy CTranslate2 CUDA library loading (e.g., libcublas.so.12) immediately."""
    try:
        import numpy as np
        probe = np.zeros(3200, dtype=np.float32)
    except ImportError:
        probe = [0.0] * 3200
    segs, _ = model.transcribe(
        probe,
        beam_size=1,
        temperature=0,
        vad_filter=False,
        without_timestamps=True,
    )
    for _ in segs:
        break


def load_whisper_model(
    model_path=None,
    *,
    device=None,
    compute_type=None,
    cpu_threads: int = 2,
    device_index: int = 0,
    local_files_only=None,
    smoke_test_cuda: bool = True,
):
    """Load Faster-Whisper with automatic venv CUDA preload and lazy-error CPU fallback."""
    from faster_whisper import WhisperModel

    mpath = model_path or MODEL_PATH
    dev = (device if device is not None else os.environ.get('TRACKB_ASR_DEVICE', 'cpu')).strip() or 'cpu'
    ct = (compute_type if compute_type is not None else os.environ.get('TRACKB_ASR_COMPUTE', 'float16' if dev == 'cuda' else 'int8')).strip()
    local_only = use_local_files_only(mpath) if local_files_only is None else bool(local_files_only)

    if dev == 'cuda':
        preload_venv_cuda_libs()
        try:
            wm = WhisperModel(
                mpath,
                device='cuda',
                device_index=device_index,
                compute_type=ct,
                cpu_threads=cpu_threads,
                local_files_only=local_only,
            )
            if smoke_test_cuda:
                _smoke_test_whisper_model(wm)
            return wm, 'cuda', ct
        except Exception as exc:
            print(
                f"[Track B ASR] CUDA unavailable for {mpath} ({type(exc).__name__}: {str(exc)[:140]}); "
                "falling back to CPU int8.",
                file=sys.stderr,
                flush=True,
            )
            dev, ct = 'cpu', 'int8'

    wm = WhisperModel(
        mpath,
        device=dev,
        compute_type=ct,
        cpu_threads=cpu_threads,
        local_files_only=local_only,
    )
    return wm, dev, ct


def initialize(ready=None, cpus=None):
    global _model, _model_device, _model_compute, _loaded_at
    os.nice(10)
    if cpus:os.sched_setaffinity(0, cpus)
    started=time.monotonic()
    _model, _model_device, _model_compute = load_whisper_model(MODEL_PATH, cpu_threads=2)
    _loaded_at=time.time()
    if ready is not None:ready.put(dict(pid=os.getpid(),load_seconds=time.monotonic()-started,loaded_at=_loaded_at))

def worker_ready():return os.getpid()

class ASRPaddingBoundaryError(ValueError):
    """An alignment candidate crosses the original PCM boundary; reject it unchanged."""

def restrict_padding_to_source(segments, source_seconds):
    """Keep measured word times inside original PCM; never clamp a crossing word."""
    import math
    kept_segments = []
    dropped = []
    for segment in segments:
        words = []
        if segment.get('text', '').strip() and not segment.get('words'):
            raise ValueError('Padded ASR segment lacks word timestamps')
        for word in segment.get('words', []):
            start, end = word['start'], word['end']
            if not all(math.isfinite(v) for v in (start, end)) or start < 0 or end < start:
                raise ValueError('Invalid padded ASR word interval')
            if start >= source_seconds:
                dropped.append(dict(word))
            elif end > source_seconds:
                if end - source_seconds <= 0.35:
                    w2 = dict(word, end=source_seconds)
                    words.append(w2)
                else:
                    raise ASRPaddingBoundaryError(
                        f"Padded ASR word crosses original PCM boundary: start={start:.9f}, "
                        f"end={end:.9f}, source_seconds={source_seconds:.9f}, word={word.get('word')!r}")
            else:
                words.append(dict(word))
        if words:
            kept_segments.append(dict(segment, words=words,
                start=words[0]['start'], end=words[-1]['end'],
                text=''.join(w['word'] for w in words)))
    if dropped and not kept_segments:
        raise ValueError('No timed words remain inside original PCM')
    return kept_segments, dropped

class ASRAlignmentError(ValueError):
    """Decoded words lack usable source timing; never substitute semantic labels."""

def require_usable_word_intervals(intervals):
    # Isolated rounded zero-width words occur in valid Whisper output. A long
    # consecutive collapse has no usable timing for the purported speech.
    collapsed = 0
    for start, end in intervals:
        collapsed = collapsed + 1 if end - start <= 1e-6 else 0
        if collapsed >= 8:
            raise ASRAlignmentError('ASR_DEGENERATE_WORD_ALIGNMENT: at least 8 consecutive zero-duration words')

def transcribe_case(case):
    global _jobs, _model, _model_device, _model_compute
    import soundfile as sf
    import numpy as np
    from scipy.signal import resample_poly
    if _model is None:raise RuntimeError('Resident model not initialized')
    started=time.monotonic();values=[]
    run_root=Path(RUN).resolve()
    for clip in case['clips']:
        path=Path(clip['path']).resolve()
        if not path.is_relative_to(run_root):raise ValueError('Audio outside this campaign')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=clip['sha256']:raise ValueError('Consumed PCM hash changed')
        source_audio,rate=sf.read(path,dtype='float32')
        source_seconds=len(source_audio)/rate
        audio=source_audio
        if rate!=16000:audio=resample_poly(audio,16000,rate)
        begin=time.monotonic();attempts=[]
        dropped_padding_words=[]
        for vad,padding_seconds in [(True,0),(False,0),(True,1),(False,1)]:
            try:
                if padding_seconds:
                    padded=np.concatenate((source_audio,np.zeros((rate,)+source_audio.shape[1:],dtype=source_audio.dtype)))
                    decode_audio=resample_poly(padded,16000,rate) if rate!=16000 else padded
                else:decode_audio=audio
                try:
                    segments,_=_model.transcribe(decode_audio,language=None,beam_size=3,temperature=0,condition_on_previous_text=False,word_timestamps=True,vad_filter=vad)
                    result=[dict(start=s.start,end=s.end,text=s.text,avg_logprob=s.avg_logprob,no_speech_prob=s.no_speech_prob,words=[dict(start=w.start,end=w.end,word=w.word,probability=w.probability) for w in (s.words or [])]) for s in segments]
                except RuntimeError as exc:
                    if _model_device != 'cpu' and is_cuda_runtime_error(exc):
                        _model, _model_device, _model_compute = load_whisper_model(MODEL_PATH, device='cpu', compute_type='int8', cpu_threads=2, smoke_test_cuda=False)
                        segments,_=_model.transcribe(decode_audio,language=None,beam_size=3,temperature=0,condition_on_previous_text=False,word_timestamps=True,vad_filter=vad)
                        result=[dict(start=s.start,end=s.end,text=s.text,avg_logprob=s.avg_logprob,no_speech_prob=s.no_speech_prob,words=[dict(start=w.start,end=w.end,word=w.word,probability=w.probability) for w in (s.words or [])]) for s in segments]
                    else:
                        raise
                if padding_seconds:
                    result,dropped_padding_words=restrict_padding_to_source(result,source_seconds)
                require_usable_word_intervals((w['start'], w['end']) for s in result for w in s['words'])
                break
            except (IndexError, ASRAlignmentError, ASRPaddingBoundaryError) as exc:attempts.append(dict(vad_filter=vad,padding_seconds=padding_seconds,error_type=type(exc).__name__,detail=str(exc)[:200]))
        else:raise RuntimeError('ASR alignment failed: '+json.dumps(attempts))
        text=''.join(s['text'] for s in result).strip()
        timed=any(s['words'] for s in result)
        if text and not timed:raise ValueError('Nonempty transcription has no word timestamps')
        values.append(dict(audio_sha256=digest,text=text,segments=result,word_timestamps_available=timed,
            silence_without_words=not text,requested_model=MODEL,model=MODEL,endpoint=f'local://resident-{_model_device}-whisper',
            device=_model_device,compute_type=_model_compute,beam_size=3,cpu_threads=2,vad_filter=vad,
            word_timestamps_restored_to_source=True,alignment_recovery_attempts=attempts,
            alignment_tail_padding_seconds=padding_seconds,original_audio_duration_seconds=source_seconds,
            discarded_padding_words=dropped_padding_words,seconds=time.monotonic()-begin))
    _jobs+=1
    return dict(case_id=case['case_id'],clips=values,worker_pid=os.getpid(),worker_job_index=_jobs,
                model_loaded_at=_loaded_at,seconds=time.monotonic()-started)

class ResidentPool:
    def __init__(self, workers=8, cpus=None):
        if not 1<=workers<=16:raise ValueError('Bounded worker count required')
        ctx=multiprocessing.get_context('spawn');self.ready_queue=ctx.Queue()
        self.executor=concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=ctx,initializer=initialize,initargs=(self.ready_queue,cpus))
        self.start=time.monotonic()
        futures=[self.executor.submit(worker_ready) for _ in range(workers)]
        self.workers=[self.ready_queue.get(timeout=180) for _ in range(workers)]
        for future in futures:future.result(timeout=10)
        self.startup_seconds=time.monotonic()-self.start
    def submit(self,case):return self.executor.submit(transcribe_case,case)
    def close(self):self.executor.shutdown(wait=True,cancel_futures=True);self.ready_queue.close()

def request(case,socket_path=SOCKET):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as client:
        client.settimeout(1200);client.connect(socket_path)
        client.sendall((json.dumps(case)+'\n').encode())
        with client.makefile('rb') as stream:result=json.loads(stream.readline(64*1024*1024))
    if 'error' in result:raise RuntimeError('Resident ASR: '+result['error'])
    return result

def wait_ready(socket_path=SOCKET,timeout=180):
    end=time.monotonic()+timeout
    while time.monotonic()<end:
        try:
            if request(dict(action='health'),socket_path).get('ready'):return
        except (ConnectionError,OSError):pass
        time.sleep(.25)
    raise TimeoutError('Resident ASR service is not ready; no per-case model fallback')

def require_word_timing(value):
    require_usable_word_intervals((w['start'], w['end']) for s in value.get('segments', []) for w in s.get('words', []))
    if value.get('silence_without_words') and not value.get('text','').strip():return
    if not value.get('word_timestamps_available'):raise ValueError('ASR_WORD_TIMESTAMPS_UNAVAILABLE')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=8);parser.add_argument('--socket',default=SOCKET);parser.add_argument('--once');args=parser.parse_args()
    cpus=sorted(os.sched_getaffinity(0))[:-8] or sorted(os.sched_getaffinity(0))
    if args.once:
        initialize(cpus=cpus);print(json.dumps(transcribe_case(json.loads(Path(args.once).read_text()))),flush=True);return
    # systemd Type=simple launch is explicit; no recordings or judges are started here.
    pool=ResidentPool(args.workers,cpus)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            try:
                case=json.loads(self.rfile.readline(1024*1024))
                if case.get('action')=='health':value=dict(ready=True,workers=pool.workers,startup_seconds=pool.startup_seconds,model=MODEL)
                else:value=pool.submit(case).result(timeout=1200)
            except Exception as exc:value=dict(error=type(exc).__name__+': '+str(exc))
            self.wfile.write((json.dumps(value)+'\n').encode())
    class Server(socketserver.ThreadingUnixStreamServer):daemon_threads=True
    path=Path(args.socket)
    if path.exists():
        try:request(dict(action='health'),str(path))
        except (ConnectionError,OSError):path.unlink()
        else:pool.close();raise RuntimeError('An ASR service already owns the socket')
    server=Server(str(path),Handler);os.chmod(path,0o600)
    def stop(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,stop)
    print(json.dumps(dict(ready=True,workers=pool.workers,socket=str(path))),flush=True)
    if os.environ.get('NOTIFY_SOCKET'):
        address=os.environ['NOTIFY_SOCKET']
        if address.startswith('@'):address='\0'+address[1:]
        with socket.socket(socket.AF_UNIX,socket.SOCK_DGRAM) as notifier:
            notifier.connect(address);notifier.sendall(b'READY=1')
    try:server.serve_forever(poll_interval=.25)
    finally:server.server_close();pool.close();path.unlink(missing_ok=True)

if __name__=='__main__':main()
