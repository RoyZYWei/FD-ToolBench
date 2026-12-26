"""Export TTS scripts for the v1 benchmark (one line per user turn).

    TRACKA_POOL=v1 python -m pool_v1.export_tts_v1      # -> tts_scripts_v1.jsonl

Fields per line
  id, turn, text            plain text (what the ASR transcript should come out as)
  text_elevenlabs_v3        text for ElevenLabs v3/v4: pauses become "..." plus a [pause] audio tag, fillers stay
                            inline (v3 has no SSML break tag, so exact silence is added afterwards, see pauses_ms)
  pauses_ms                 [{after_char, ms}] where to splice exact silence into the audio afterwards
                            (after_char is an offset into `text`)
  acting_note, speaker      voice direction and a suggested speaker slot (spk01..spk12, round robin by scenario)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
PAUSE = re.compile(r"\s*\[pause (\d+(?:\.\d+)?)s\]")


def convert(annotated):
    text, el, pauses, i = "", "", [], 0
    for m in PAUSE.finditer(annotated):
        chunk = annotated[i:m.start()].rstrip().rstrip(",")
        text += chunk + "..."
        el += chunk + "... [pause]"
        pauses.append({"after_char": len(text), "ms": int(float(m.group(1)) * 1000)})
        i = m.end()
    text += annotated[i:]
    el += annotated[i:]
    return re.sub(r"\s+", " ", text).strip(), re.sub(r"\s+", " ", el).strip(), pauses


def main(out=ROOT / "tts_scripts_v1.jsonl"):
    bench = json.loads((ROOT / "benchmark_trackA_v1.json").read_text())
    n = 0
    with open(out, "w") as f:
        for k, s in enumerate(bench["scenarios"]):
            for t, d in enumerate(s["dialogue"]):
                text, el, pauses = convert(d["user_annotated"])
                f.write(json.dumps({"id": s["id"], "turn": t, "text": text, "text_elevenlabs_v3": el,
                                    "pauses_ms": pauses, "acting_note": s["acting_notes"],
                                    "speaker": f"spk{k % 12 + 1:02d}"}, ensure_ascii=False) + "\n")
                n += 1
    print(f"{n} user turns -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
