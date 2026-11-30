"""Show Kokoro's phoneme vocabulary, and the IPA of some Italian text.

Use it to decide what to put in "from" and "to" in your settings file.

Usage:
    python scripts/show_phonemes.py                       # vocabulary only
    python scripts/show_phonemes.py data/example.toml     # + IPA of the file's text
    python scripts/show_phonemes.py "Ciao, come stai?"    # + IPA of this text
"""

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so Python finds the phoneme_lab package
sys.stdout.reconfigure(encoding="utf-8")  # IPA symbols in the Windows terminal

from phoneme_lab.chunking import split_sentences  # noqa: E402
from phoneme_lab.config import load_settings  # noqa: E402
from phoneme_lab.phonemes import ItalianG2P, load_vocab  # noqa: E402


def main():
    vocab = load_vocab()
    symbols = sorted(s for s in vocab if s != " ")
    print(f"Kokoro vocabulary ({len(symbols)} symbols, plus space):")
    print("  " + "  ".join(symbols))

    if len(sys.argv) < 2:
        return
    arg = sys.argv[1]
    text = load_settings(arg).text if arg.endswith(".toml") else arg

    g2p = ItalianG2P(vocab)
    counts = Counter()
    print("\nIPA per sentence  (tokens = number of IPA symbols):")
    for i, sentence in enumerate(split_sentences(text), start=1):
        ipa = g2p(sentence)
        counts.update(c for c in ipa if c != " ")
        print(f"\n{i:2d}. {sentence}\n    {ipa}    [{len(ipa)} tokens]")

    print("\nSymbols used in this text (symbol × count):")
    print("  " + "  ".join(f"{s}×{n}" for s, n in counts.most_common()))


if __name__ == "__main__":
    main()
