"""Text → IPA, Kokoro's phoneme vocabulary, and phoneme substitution."""

import json
import re

from huggingface_hub import hf_hub_download
from kokoro import KPipeline

from . import REPO_ID


def load_vocab() -> dict[str, int]:
    """Kokoro's vocabulary: every IPA symbol it can pronounce → its token id.

    Each symbol is ONE character and ONE token, so `len(ipa)` is the token count.
    """
    config_path = hf_hub_download(REPO_ID, "config.json")
    with open(config_path, encoding="utf-8") as f:
        return json.load(f)["vocab"]


class ItalianG2P:
    """Grapheme-to-phoneme: Italian text → IPA string (uses espeak-ng internally)."""

    def __init__(self, vocab: dict[str, int]):
        # model=False: we only need the text-to-IPA part of the pipeline here.
        self.pipeline = KPipeline(lang_code="i", repo_id=REPO_ID, model=False)
        self.vocab = vocab

    def __call__(self, text: str) -> str:
        ipa, _ = self.pipeline.g2p(text)
        # Kokoro silently skips symbols it does not know, so we drop them here
        # (and say so) to keep the IPA we show identical to what is spoken.
        unknown = sorted({c for c in ipa if c not in self.vocab})
        if unknown:
            print(f"  note: dropping symbols not in Kokoro's vocab {unknown} from: {text!r}")
            ipa = "".join(c for c in ipa if c in self.vocab)
        return re.sub(r"\s+", " ", ipa).strip()

    def load_voice(self, voice: str):
        return self.pipeline.load_voice(voice)


def check_symbols(symbols: str, vocab: dict[str, int], what: str) -> None:
    """Raise an error if `symbols` contains anything Kokoro cannot pronounce."""
    unknown = [c for c in symbols if c not in vocab]
    if unknown:
        raise ValueError(
            f"{what} {symbols!r} contains {unknown}, which is not in Kokoro's vocab. "
            "Run `python scripts/show_phonemes.py` to list the allowed symbols."
        )


def substitute(ipa: str, source: str, target: str, extra: dict[str, str] | None = None):
    """Replace every `source` in `ipa` with `target`.

    extra: more {source: target} pairs replaced in the same pass, e.g.
           {"S": "θθ"} so that the long s changes together with s.
           Longer sources are matched first.

    Returns (new_ipa, source_spans, target_spans):
      source_spans: [start, end] of each replaced part in the ORIGINAL ipa
      target_spans: [start, end] of each inserted part in the NEW ipa
    The spans are used to highlight the changes in the HTML report.
    """
    pieces, source_spans, target_spans = [], [], []
    new_length = 0
    pos = 0
    replacements = {source: target, **(extra or {})}
    pattern = "|".join(re.escape(s) for s in sorted(replacements, key=len, reverse=True))
    for match in re.finditer(pattern, ipa):
        new = replacements[match.group()]
        unchanged = ipa[pos:match.start()]
        pieces += [unchanged, new]
        new_length += len(unchanged)
        source_spans.append([match.start(), match.end()])
        target_spans.append([new_length, new_length + len(new)])
        new_length += len(new)
        pos = match.end()
    pieces.append(ipa[pos:])
    return "".join(pieces), source_spans, target_spans
