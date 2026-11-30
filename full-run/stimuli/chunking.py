"""Group sentences into chunks for Kokoro.

Kokoro reads at most 510 tokens at once. We synthesize chunks of
min_tokens..max_tokens (default 100..250) that always start and end at a
sentence boundary. All conditions use the SAME chunks: sizes are measured on
the longest condition (tʰ and kʰ add a token each), so a chunk never holds
different sentences in different conditions.
"""


def split_long(texts: dict[str, str], max_tokens: int) -> list[dict[str, str]]:
    """Split one sentence (given in every condition) after , ; : if it is too long.

    The split is made at the same word in every condition, so the parts still
    correspond. Each part is kept as short as needed, greedily.
    """
    if max(len(t) for t in texts.values()) <= max_tokens:
        return [texts]
    words = {c: t.split(" ") for c, t in texts.items()}
    any_words = next(iter(words.values()))
    if any(len(w) != len(any_words) for w in words.values()):
        raise ValueError("conditions have a different number of words; cannot split the sentence")

    parts, start = [], 0
    while start < len(any_words):
        best = None
        for end in range(start + 1, len(any_words) + 1):
            part = {c: " ".join(w[start:end]) for c, w in words.items()}
            if max(len(p) for p in part.values()) > max_tokens:
                break
            if end == len(any_words) or any_words[end - 1][-1:] in ",;:":
                best = end
        if best is None:
            raise ValueError(f"cannot split this sentence below {max_tokens} tokens at , ; : -> "
                             f"{texts[next(iter(texts))]}")
        parts.append({c: " ".join(w[start:best]) for c, w in words.items()})
        start = best
    return parts


def make_chunks(lengths: list[int], min_tokens: int, max_tokens: int) -> list[list[int]]:
    """Group consecutive sentences into chunks (lists of sentence indexes).

    lengths: token count of each sentence (longest condition).
    Sentences are added while the chunk stays <= max_tokens (sentences are
    joined by one space = one token). A short last chunk is merged into the
    previous one when that still fits.
    """

    def size(chunk):
        return sum(lengths[i] for i in chunk) + len(chunk) - 1

    chunks, current = [], []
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
            print(f"  note: chunk with sentences {[i + 1 for i in chunk]} has {size(chunk)} tokens "
                  f"(< {min_tokens}); the neighbouring sentences are too long to join it.")
    return chunks


def chunk_size(chunk: list[int], lengths: list[int]) -> int:
    return sum(lengths[i] for i in chunk) + len(chunk) - 1
