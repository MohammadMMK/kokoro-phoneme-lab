"""Write the HTML report: fills report_template.html with the results as JSON.

The audio is embedded in the page (as lossless FLAC, base64-encoded), so the
single index.html file works on its own: you can e-mail or move it without
the audio folder.
"""

import base64
import copy
import html
import io
import json
from pathlib import Path

import soundfile as sf

TEMPLATE = Path(__file__).with_name("report_template.html")


def audio_data_uri(wav_path: Path) -> str:
    """Read a .wav file and return it as an embeddable FLAC "data:" URI."""
    audio, sample_rate = sf.read(wav_path, dtype="int16")  # int16 = exactly the samples in the .wav
    buffer = io.BytesIO()
    sf.write(buffer, audio, sample_rate, format="FLAC")
    return "data:audio/flac;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def write_report(path: Path, title: str, data: dict) -> None:
    """Write the page to `path`. Audio paths in `data` are relative to the page's folder."""
    data = copy.deepcopy(data)  # keep the caller's data (with file names) unchanged
    folder = path.parent
    for sentence in data["sentences"]:
        for version in sentence["versions"]:
            version["audio"] = audio_data_uri(folder / version["audio"])
    data["full_audio"] = [audio_data_uri(folder / f) for f in data["full_audio"]]

    page = TEMPLATE.read_text(encoding="utf-8")
    # "</" is escaped so the JSON can never close the <script> tag early.
    data_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = page.replace("__TITLE__", html.escape(title)).replace("__DATA__", data_json)
    path.write_text(page, encoding="utf-8")
