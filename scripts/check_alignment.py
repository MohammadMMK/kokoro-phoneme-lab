"""Check that the phoneme times line up with the audio.

The phoneme times come from Kokoro's predicted durations, corrected by
ALIGNMENT_LAG in phoneme_lab/synth.py. This script moves all phoneme times by
an extra shift and measures, with Praat, how voiced the vowels and the
voiceless consonants (p t k s f ...) are. With the right alignment vowels are
voiced and voiceless consonants are not, so the best "separation" should be at
a shift of about 0 ms.

Usage (after scripts/generate.py):
    python scripts/check_alignment.py data/example.toml
"""

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so Python finds the phoneme_lab package
sys.stdout.reconfigure(encoding="utf-8")  # IPA symbols in the Windows terminal

from phoneme_lab.acoustics import voicing_percent  # noqa: E402
from phoneme_lab.config import load_settings  # noqa: E402

VOICELESS = set("ptksSfʃʧʦɸ")
VOWELS = set("aeiouɛɔ")
MODIFIERS = "ʰᵝʲː"  # skip symbols followed by these, to keep it simple


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    out_dir = ROOT / "outputs" / load_settings(sys.argv[1]).name
    results = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))

    print("extra shift   vowels voiced   voiceless voiced   separation")
    for shift in np.arange(-0.05, 0.0751, 0.0125):
        vowels, voiceless = [], []
        for sentence in results["sentences"]:
            for version in sentence["versions"]:
                path = str(out_dir / version["audio"])
                times = version["times"] + [sf.info(path).duration]
                ipa = version["ipa"]
                for j, symbol in enumerate(ipa):
                    if symbol not in VOICELESS | VOWELS or ipa[j + 1:j + 2] in list(MODIFIERS):
                        continue
                    start, end = times[j] - shift, times[j + 1] - shift
                    if start < 0 or end - start < 0.02:
                        continue
                    (vowels if symbol in VOWELS else voiceless).append(voicing_percent(path, start, end))
        print(f"{1000 * shift:+8.1f} ms   {np.mean(vowels):10.1f} %   {np.mean(voiceless):12.1f} %"
              f"   {np.mean(vowels) - np.mean(voiceless):10.1f}")


if __name__ == "__main__":
    main()
