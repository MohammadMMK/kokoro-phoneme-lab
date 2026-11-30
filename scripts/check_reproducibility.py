"""Check that generation is deterministic.

Synthesizes the same sentence several times, with other text generated in
between and with a freshly loaded model, and checks that every result is
bit-for-bit identical. It also shows that WITHOUT the fixed seed the audio
changes from run to run.

Usage:
    python scripts/check_reproducibility.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so Python finds the phoneme_lab package
sys.stdout.reconfigure(encoding="utf-8")  # IPA symbols in the Windows terminal

from phoneme_lab.phonemes import ItalianG2P, load_vocab  # noqa: E402
from phoneme_lab.synth import Synthesizer  # noqa: E402


def main():
    g2p = ItalianG2P(load_vocab())
    voice = g2p.load_voice("if_sara")
    ipa = g2p("Il piccolo Pietro aspettava il treno per Padova.")
    other = g2p("Una frase diversa, generata nel mezzo.")

    synth = Synthesizer(voice, seed=42)
    first, _ = synth.synthesize(ipa, len(ipa))
    synth.synthesize(other, len(other))           # something else in between
    second, _ = synth.synthesize(ipa, len(ipa))
    third, _ = Synthesizer(voice, seed=42).synthesize(ipa, len(ipa))  # new model

    same = np.array_equal(first, second) and np.array_equal(first, third)
    print(f"With a fixed seed:  identical = {same}")

    # For comparison: the same call without resetting the seed.
    torch.manual_seed(1)
    a = synth.model(ipa, voice[len(ipa) - 1]).numpy()
    b = synth.model(ipa, voice[len(ipa) - 1]).numpy()
    print(f"Without the seed:   identical = {np.array_equal(a, b)}, "
          f"max difference = {np.abs(a - b).max():.4f}")

    print("PASS" if same else "FAIL")
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
