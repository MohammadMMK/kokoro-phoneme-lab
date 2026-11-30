"""Check that the audio can be reproduced bit for bit.

Loads a fresh model, synthesizes the first chunk of every condition again,
and compares the samples with the start of that condition's full.wav. Then it
repeats one chunk without resetting the seed, to show that the seed matters.

Usage (after generate.py):
    python scripts/check_reproducibility.py configs/story_1_p1_half.toml
"""

import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from stimuli.config import load_settings  # noqa: E402
from stimuli.synth import SAMPLE_RATE, Synthesizer  # noqa: E402


def as_int16(audio: np.ndarray) -> np.ndarray:
    """The samples exactly as they are stored in a 16-bit .wav."""
    buffer = io.BytesIO()
    sf.write(buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    buffer.seek(0)
    return sf.read(buffer, dtype="int16")[0]


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    settings = load_settings(sys.argv[1])
    out_dir = ROOT / "outputs" / settings.name
    synth = Synthesizer(settings.voice, settings.speed, settings.seed, settings.alignment_lag_ms)

    ok = True
    for cond in settings.conditions:
        meta = json.loads((out_dir / cond / "metadata.json").read_text(encoding="utf-8"))
        chunk = meta["chunks"][0]
        sents = [meta["sentences"][i - 1] for i in chunk["sentences"]]
        ipa = " ".join(s["ipa"] for s in sents)
        audio, _ = synth.synthesize(ipa, chunk["style_length"])
        new = as_int16(audio)
        stored = sf.read(out_dir / cond / "full.wav", dtype="int16", frames=len(new))[0]
        same = np.array_equal(new, stored)
        ok &= same
        print(f"{cond:15s} chunk 1 identical to full.wav: {same}")

    # Without resetting the seed, two calls differ.
    style = synth.voice_pack[chunk["style_length"] - 1]
    torch.manual_seed(1)
    a = synth.model(ipa, style, speed=settings.speed).numpy()
    b = synth.model(ipa, style, speed=settings.speed).numpy()
    print(f"without the seed reset: identical = {np.array_equal(a, b)}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
