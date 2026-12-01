"""Read the manipulated IPA stories, check them, and find every change.

Each condition folder holds the same story in Kokoro IPA, one sentence per
line. The manipulated conditions differ from the reference ("original") only
where a source phoneme (s, t, k) was replaced by one of the mapping sets.
`align` walks the reference and a condition side by side and returns every
replacement with its position and set, which gives the highlighting in the
HTML, the metadata, and the checks below.
"""

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download

from . import REPO_ID


def load_vocab() -> dict[str, int]:
    """Kokoro's vocabulary: IPA symbol -> token id. One symbol = one character = one token."""
    with open(hf_hub_download(REPO_ID, "config.json"), encoding="utf-8") as f:
        return json.load(f)["vocab"]


def read_sentences(path: Path, vocab: dict[str, int]) -> tuple[list[str], dict[str, int]]:
    """One sentence per non-empty line. Symbols Kokoro does not know are removed.

    Kokoro would skip them anyway; removing them keeps the IPA we store
    identical to what is spoken. Returns (sentences, {removed symbol: count}).
    """
    sentences, removed = [], {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if not line:
            continue
        for ch in line:
            if ch not in vocab:
                removed[ch] = removed.get(ch, 0) + 1
        sentences.append("".join(ch for ch in line if ch in vocab))
    return sentences, removed


@dataclass
class Change:
    """One replaced phoneme. Positions are character (= token) indexes in a sentence."""

    ref_start: int   # in the reference IPA
    ref_end: int
    start: int       # in the manipulated IPA
    end: int
    source: str      # e.g. "t"
    target: str      # e.g. "tʰ"
    set: str         # mapping set, e.g. "2"
    cluster: str = ""  # "st" / "sk" when this phoneme is part of such a cluster

    def as_dict(self):
        return asdict(self)


def _walk(reference: str, manipulated: str, mappings: dict[str, dict[str, str]]):
    """Match `manipulated` to `reference` unit by unit.

    A unit is a source in the mappings (s, t, k, or a longer one such as the
    long s "sː"; longer sources are tried first) or any other single symbol.
    Returns (ref_start, ref_end, start, end, set) per unit: the part of
    `manipulated` it became and the mapping set (None if unchanged).
    Raises ValueError if the two differ in anything other than a replacement.
    """
    options = {}  # source -> [(replacement, set)], longest replacement first
    for set_name, mapping in mappings.items():
        for source, target in mapping.items():
            options.setdefault(source, []).append((target, set_name))
    for source in options:
        options[source].sort(key=lambda o: -len(o[0]))
    sources = sorted(options, key=len, reverse=True)

    units = []
    i = j = 0
    while i < len(reference):
        for source in sources:
            if reference.startswith(source, i):
                match = next(((t, s) for t, s in options[source] if manipulated.startswith(t, j)), None)
                if match:
                    target, set_name = match
                    units.append((i, i + len(source), j, j + len(target), set_name))
                    i, j = i + len(source), j + len(target)
                    break
        else:
            if manipulated[j:j + 1] != reference[i]:
                raise ValueError(f"unexpected symbol at {i}: {reference[max(0, i - 8):i + 8]!r} "
                                 f"vs {manipulated[max(0, j - 8):j + 8]!r}")
            units.append((i, i + 1, j, j + 1, None))
            i, j = i + 1, j + 1
    if j != len(manipulated):
        raise ValueError(f"extra symbols at the end: {manipulated[j:]!r}")
    return units


def align(reference: str, manipulated: str, mappings: dict[str, dict[str, str]]):
    """Find every replacement in `manipulated` relative to `reference`.

    Returns (changes, unchanged): unchanged = reference positions of single
    source phonemes (s, t, k) that were left as they are.
    Raises ValueError if the two differ in anything other than a replacement.
    """
    sources = {s for mapping in mappings.values() for s in mapping}
    changes, unchanged = [], []
    for ref_start, ref_end, start, end, set_name in _walk(reference, manipulated, mappings):
        if set_name is not None:
            changes.append(Change(ref_start, ref_end, start, end, reference[ref_start:ref_end],
                                  manipulated[start:end], set_name))
        elif reference[ref_start] in sources:
            unchanged.append(ref_start)

    # Mark s+t and s+k clusters (adjacent in the reference).
    by_pos = {c.ref_start: c for c in changes}
    for c in changes:
        nxt = by_pos.get(c.ref_end)
        if c.source == "s" and nxt is not None and nxt.source in ("s", "t", "k"):
            c.cluster = nxt.cluster = "s" + nxt.source
    return changes, unchanged


def split_geminates(reference: str, changes: list[Change], mappings: dict[str, dict[str, str]]):
    """Long consonants in the reference and how each was realised.

    Returns (realisations, problems). realisations: "sː→θθ", "tː→ʦː", ...
    problems: a long consonant that has its own source in the mappings (e.g. "sː")
    but was replaced as a short one plus ː (e.g. "θː" instead of "θθ").
    """
    long_sources = {s for mapping in mappings.values() for s in mapping if s.endswith("ː")}
    realisations, problems = [], []
    for c in changes:
        if c.source.endswith("ː"):
            realisations.append(f"{c.source}→{c.target}")
        elif reference[c.ref_end:c.ref_end + 1] == "ː":
            if c.source + "ː" in long_sources:
                problems.append(f"long {c.source} written {c.target}ː; allowed: "
                                f"{sorted(m[c.source + 'ː'] for m in mappings.values())}")
            realisations.append(f"{c.source}ː→{c.target}ː")
    return realisations, problems


def cluster_realisations(reference: str, changes: list[Change]) -> list[tuple[str, str, int]]:
    """Every long s (ss) and s+t / s+k in the reference: (cluster, how it was realised, position).

    Also catches clusters where only one of the two phonemes was replaced.
    """
    by_pos = {c.ref_start: c for c in changes}
    found = []
    i = 0
    while i < len(reference) - 1:
        if reference[i] == "s" and reference[i + 1] in "stk":
            first, second = by_pos.get(i), by_pos.get(i + 1)
            realised = (first.target if first else "s") + (second.target if second else reference[i + 1])
            found.append((reference[i:i + 2], realised, i))
            i += 2
        else:
            i += 1
    return found


def first_part(reference: list[str], fraction: float) -> int:
    """Number of sentences to read: the sentence end closest to `fraction` of all tokens."""
    if fraction >= 1:
        return len(reference)
    lengths = [len(s) + 1 for s in reference]  # +1 for the space between sentences
    goal = fraction * sum(lengths)
    total, best, best_gap = 0, 1, float("inf")
    for n, length in enumerate(lengths, start=1):
        total += length
        if abs(total - goal) < best_gap:
            best, best_gap = n, abs(total - goal)
    return best
