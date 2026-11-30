"""Split text into sentences and group sentences into chunks for Kokoro.

Kokoro reads at most 510 tokens at once. We aim for chunks of
`min_tokens`..`max_tokens` (default 100..250) that always end at a sentence end.
"""

import re


def split_sentences(text: str) -> list[str]:
    """Split after . ! ? … (followed by a space or a line break)."""
    text = re.sub(r"\s+", " ", text).strip()
    return [s for s in re.split(r"(?<=[.!?…])\s+", text) if s]


def split_clauses(sentence: str) -> list[str]:
    """Split a long sentence after , ; : (used only if a sentence is too long)."""
    return [s for s in re.split(r"(?<=[,;:])\s+", sentence) if s]


def make_chunks(lengths: list[int], min_tokens: int, max_tokens: int) -> list[list[int]]:
    """Group consecutive sentences into chunks.

    lengths: token count of each sentence.
    Returns a list of chunks; each chunk is a list of sentence indexes.

    Rule: keep adding sentences while the chunk stays <= max_tokens.
    A short last chunk is merged into the previous one when that still fits.
    (Sentences are joined by one space, which is also one token.)
    """

    def size(chunk):
        return sum(lengths[i] for i in chunk) + len(chunk) - 1

    chunks: list[list[int]] = []
    current: list[int] = []
    for i in range(len(lengths)):
        if current and size(current + [i]) > max_tokens:
            chunks.append(current)
            current = []
        current.append(i)
    if current:
        chunks.append(current)

    if len(chunks) > 1 and size(chunks[-1]) < min_tokens and size(chunks[-2] + chunks[-1]) <= max_tokens:
        chunks[-2] += chunks.pop()

    for chunk in chunks:
        if size(chunk) < min_tokens:
            print(f"  note: chunk with sentences {[i + 1 for i in chunk]} has only "
                  f"{size(chunk)} tokens (< {min_tokens}); the text around it does not allow more.")
    return chunks
