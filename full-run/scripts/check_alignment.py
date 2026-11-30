"""Check that the phoneme times line up with the audio (the "duration mismatch").

Phoneme times come from Kokoro's predicted durations, corrected by
`alignment_lag_ms` (settings file, see stimuli/synth.py). This script shifts all times by an extra
amount and measures with Praat how voiced the vowels and the voiceless
consonants are. With the right alignment, vowels are voiced and voiceless
consonants are not, so the best "separation" should be at about 0 ms.

Usage (after generate.py):
    python scripts/check_alignment.py configs/story_1_p1_half.toml
"""

import json
import sys
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from stimuli.config import load_settings  # noqa: E402

VOICELESS = set("ptkfʃʧʦθx")   # single-symbol voiceless consonants
VOWELS = set("aeiouɛɔ")
MODIFIERS = set("ʰː")            # skip symbols followed by these (keeps it simple)


def voiced_intervals(path: str):
    sound = parselmouth.Sound(path)
    pp = call(sound, "To PointProcess (periodic, cc)", 60, 400)
    pulses = np.array([call(pp, "Get time from index", i) for i in range(1, call(pp, "Get number of points") + 1)])
    gaps = np.diff(pulses)
    return [(a, b) for a, b, g in zip(pulses[:-1], pulses[1:], gaps) if g <= 0.02]


def voiced_share(intervals, start, end):
    return 100 * sum(max(0.0, min(b, end) - max(a, start)) for a, b in intervals) / (end - start)


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    settings = load_settings(sys.argv[1])
    out_dir = ROOT / "outputs" / settings.name

    print("condition       best shift   (separation at 0 ms / at best)")
    shifts = np.arange(-0.04, 0.02001, 0.0025)
    totals = np.zeros(len(shifts))
    for cond in settings.conditions:
        meta = json.loads((out_dir / cond / "metadata.json").read_text(encoding="utf-8"))
        intervals = voiced_intervals(str(out_dir / cond / "full.wav"))
        seps = []
        for shift in shifts:
            vowels, voiceless = [], []
            for s in meta["sentences"]:
                ipa, times = s["ipa"], s["phoneme_starts_s"] + [s["speech_end_s"]]
                for j, symbol in enumerate(ipa):
                    if symbol not in VOICELESS | VOWELS or ipa[j + 1:j + 2] in MODIFIERS:
                        continue
                    start, end = times[j] - shift, times[j + 1] - shift
                    if end - start < 0.02:
                        continue
                    (vowels if symbol in VOWELS else voiceless).append(voiced_share(intervals, start, end))
            seps.append(np.mean(vowels) - np.mean(voiceless))
        seps = np.array(seps)
        totals += seps
        zero = int(np.argmin(np.abs(shifts)))
        print(f"{cond:15s} {1000 * shifts[seps.argmax()]:+7.1f} ms   ({seps[zero]:.1f} / {seps.max():.1f} points)")
    print(f"{'all':15s} {1000 * shifts[totals.argmax()]:+7.1f} ms")
    print("A best shift near 0 ms means alignment_lag_ms is right (steps are 2.5 ms).")


if __name__ == "__main__":
    main()
