import wave
from pathlib import Path
from .io import read, write, digest

GAP_SPLIT_MS = 350.0


def extract_pcm(d, key, run):
    out = run / "evidence" / key
    out.mkdir(parents=True, exist_ok=True)
    events = read(d / "trace.json")["events"]
    files = {f: digest(d / f) for f in ["trace.json", "audio.json", "input-capture.json", "scenario.json"]}
    if (out / "source.json").exists():
        row = read(out / "source.json")
        assert row["sha256"] == files
        return row
    audio = read(d / "audio.json")
    clips = []
    for a in audio:
        path = Path(a["path"])
        assert digest(path) == a["sha256"], str(path)
        spans = sorted(
            [e for e in events if e["type"] == "playback.segment" and e["utterance_id"] == a["utterance_id"]],
            key=lambda e: e["t_ms"],
        )
        if not spans:
            continue
        with wave.open(str(path), "rb") as w:
            assert w.getnchannels() == 1 and w.getsampwidth() == 2
            rate = w.getframerate()
            pcm = w.readframes(w.getnframes())
        # Partition playback spans into contiguous bursts whenever real-time gap >= GAP_SPLIT_MS
        # so Whisper never bleeds word boundaries across silent pauses between utterances.
        groups = []
        previous = -1
        for e in spans:
            lo, hi = e["sample_start"], e["sample_end"]
            assert previous <= lo < hi <= len(pcm) // 2
            previous = hi
            if groups and (e["t_ms"] - groups[-1][-1]["end_ms"]) >= GAP_SPLIT_MS:
                groups.append([e])
            elif groups:
                groups[-1].append(e)
            else:
                groups.append([e])
        for grp in groups:
            chunks = []
            mapping = []
            offset = 0
            for e in grp:
                lo, hi = e["sample_start"], e["sample_end"]
                chunks.append(pcm[lo * 2 : hi * 2])
                m = dict(
                    sample_start=offset,
                    sample_end=offset + hi - lo,
                    source_sample_start=lo,
                    source_sample_end=hi,
                    played_start_ms=e["t_ms"],
                    played_end_ms=e["end_ms"],
                )
                if (
                    mapping
                    and abs(mapping[-1]["played_end_ms"] - m["played_start_ms"]) < 0.1
                    and mapping[-1]["source_sample_end"] == lo
                ):
                    mapping[-1].update(
                        sample_end=m["sample_end"],
                        source_sample_end=hi,
                        played_end_ms=m["played_end_ms"],
                    )
                else:
                    mapping.append(m)
                offset += hi - lo
            idx = len(clips)
            dest = out / f"played-{idx:03}.wav"
            with wave.open(str(dest), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(b"".join(chunks))
            clips.append(
                dict(
                    evidence_id=f"clip.{idx}",
                    utterance_id=a["utterance_id"],
                    path=str(dest),
                    sha256=digest(dest),
                    source_audio=str(path),
                    source_sha256=a["sha256"],
                    received_samples=len(pcm) // 2,
                    played_samples=offset,
                    sample_rate=rate,
                    mapping=mapping,
                )
            )
    row = dict(
        key=key,
        source=str(d),
        sha256=files,
        playback_evidence="simulated PCM sink consumed samples; not hardware audio receipt",
        clips=clips,
    )
    write(out / "source.json", row)
    return row
