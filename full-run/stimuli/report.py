"""Write one HTML page with every condition (fills report_template.html).

Each condition's whole-text audio is embedded once, as lossless FLAC
(the same samples as full.wav). Sentence playback seeks inside that audio,
so the page holds no duplicate clips and works on its own.
"""

import base64
import html
import io
import json
from pathlib import Path

import soundfile as sf

TEMPLATE = Path(__file__).with_name("report_template.html")


def flac_data_uri(wav_path: Path) -> str:
    audio, sample_rate = sf.read(wav_path, dtype="int16")  # exactly the samples in the .wav
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="FLAC")
    return "data:audio/flac;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def write_report(path: Path, run: dict, results: dict, out_dir: Path) -> None:
    conditions = []
    for name, meta in results.items():
        conditions.append({
            "name": name,
            "sets": meta["allowed_sets"],
            "duration": meta["duration_s"],
            "summary": meta["summary"],
            "audio": flac_data_uri(out_dir / name / meta["audio"]),
            "sentences": [{
                "ipa": s["ipa"],
                "start": s["start_s"],
                "end": s["end_s"],
                "times": s["phoneme_starts_s"],
                "speech_end": s["speech_end_s"],
                "chunk": s["chunk"],
                "changes": [[c["ref_start"], c["ref_end"], c["start"], c["end"], c["set"]] for c in s["changes"]],
            } for s in meta["sentences"]],
        })
    first = next(iter(results.values()))
    data = {
        "run": run,
        "reference": [s["reference_ipa"] for s in first["sentences"]],
        "conditions": conditions,
    }
    title = f"{run['story']} · sentences {run['sentences_used']} · {run['voice']}"
    page = TEMPLATE.read_text(encoding="utf-8")
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")  # never close <script> early
    page = page.replace("__TITLE__", html.escape(title)).replace("__DATA__", data_json)
    path.write_text(page, encoding="utf-8")
