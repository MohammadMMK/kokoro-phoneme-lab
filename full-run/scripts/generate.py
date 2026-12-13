"""Synthesize every condition of a story and write audio, metadata and one HTML page.

Usage:
    python scripts/generate.py configs/story_1_p1_half.toml

Output (outputs/<name>/):
    index.html                    all conditions on one page (audio built in)
    run.json                      settings, chosen sentences, chunks, checks, versions
    <condition>/full.wav          the whole text
    <condition>/sentences/sNN.wav one clip per sentence (cut from the same audio)
    <condition>/metadata.json     everything about this condition (times, changes, chunks)
    <condition>/phonemes.tsv      one row per phoneme, with start and end times
    <condition>/changes.tsv       one row per replaced phoneme, with set and times
"""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so Python finds the stimuli package
sys.stdout.reconfigure(encoding="utf-8")  # IPA in the Windows terminal

from stimuli import REPO_ID  # noqa: E402
from stimuli.chunking import chunk_size, make_chunks, split_long  # noqa: E402
from stimuli.conditions import (align, cluster_realisations, first_part, load_vocab,  # noqa: E402
                                read_sentences, split_geminates)
from stimuli.config import load_settings  # noqa: E402
from stimuli.report import write_report  # noqa: E402
from stimuli.synth import SAMPLE_RATE, Synthesizer, model_revision  # noqa: E402


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_texts(settings, vocab):
    """Read the reference and every condition; return the chosen sentences per condition."""
    names = [settings.reference, *settings.conditions]
    texts, removed = {}, {}
    for name in names:
        path = settings.data_dir / name / f"{settings.story}.txt"
        texts[name], removed[name] = read_sentences(path, vocab)
        if removed[name]:
            print(f"  note: {name}: removed symbols Kokoro cannot read: {removed[name]}")
    counts = {name: len(t) for name, t in texts.items()}
    if len(set(counts.values())) != 1:
        raise ValueError(f"conditions have different numbers of sentences: {counts}")

    # Kokoro's phonemizer writes long s as one symbol "S"; the input files write "sː".
    for name in names:
        texts[name] = [t.replace("S", "sː") for t in texts[name]]

    n = first_part(texts[settings.reference], settings.fraction)
    total = len(texts[settings.reference])
    print(f"{settings.story}: using sentences 1-{n} of {total} (fraction {settings.fraction})")

    # Split any sentence that is too long for a chunk (same split in every condition).
    sentences = []  # list of {condition: ipa}, reference included
    source_line = []
    for i in range(n):
        for part in split_long({name: texts[name][i] for name in names}, settings.max_tokens):
            sentences.append(part)
            source_line.append(i + 1)
    return sentences, source_line, n, total, removed


def check_changes(settings, sentences):
    """Align every condition with the reference and check sets and clusters."""
    allowed = set(settings.allowed_clusters)
    changes, problems = {}, []
    for cond, sets in settings.conditions.items():
        changes[cond] = []
        for i, s in enumerate(sentences):
            found, unchanged = align(s[settings.reference], s[cond], settings.mappings)
            for c in found:
                if c.set not in sets:
                    problems.append(f"{cond} sentence {i + 1}: {c.source}->{c.target} is from set {c.set}, "
                                    f"but this condition may only use sets {sets}")
            for problem in split_geminates(s[settings.reference], found, settings.mappings)[1]:
                problems.append(f"{cond} sentence {i + 1}: {problem}")
            for cluster, realised, pos in cluster_realisations(s[settings.reference], found):
                if allowed and realised not in allowed:
                    problems.append(f"{cond} sentence {i + 1}: cluster {cluster} realised as {realised!r} "
                                    f"(allowed: {sorted(allowed)})")
            changes[cond].append({"changes": found, "unchanged": unchanged})
    if problems:
        raise ValueError("The input does not follow the rules:\n  " + "\n  ".join(problems))
    return changes


def summarise(entries, reference_sentences, mappings):
    """Counts of replacements per source/target/set, of clusters and of long consonants."""
    geminates = Counter()
    per_target = Counter()
    per_set = Counter()
    clusters = Counter()
    unchanged = Counter()
    for entry, ref in zip(entries, reference_sentences):
        for c in entry["changes"]:
            per_target[f"{c.source}→{c.target}"] += 1
            per_set[c.set] += 1
        for cluster, realised, _ in cluster_realisations(ref, entry["changes"]):
            clusters[f"{cluster}→{realised}"] += 1
        geminates.update(split_geminates(ref, entry["changes"], mappings)[0])
        for pos in entry["unchanged"]:
            unchanged[ref[pos]] += 1
    return {"replacements": dict(sorted(per_target.items())), "per_set": dict(sorted(per_set.items())),
            "clusters": dict(sorted(clusters.items())), "geminates": dict(sorted(geminates.items())),
            "unchanged_source_phonemes": dict(unchanged)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("settings", help="path to a .toml file, e.g. configs/story_1_p1_half.toml")
    args = parser.parse_args()
    settings = load_settings(args.settings)
    conditions = list(settings.conditions)
    ref = settings.reference

    out_dir = ROOT / "outputs" / settings.name
    for cond in conditions:  # remove the results of an earlier run
        shutil.rmtree(out_dir / cond, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read and check the input.
    print("Reading and checking the IPA...")
    vocab = load_vocab()
    sentences, source_line, n_used, n_total, removed = load_texts(settings, vocab)
    changes = check_changes(settings, sentences)
    cluster_note = (f"every s+t / s+k cluster is one of {settings.allowed_clusters}"
                    if settings.allowed_clusters else "s+t / s+k clusters not checked")
    print(f"  all {len(conditions)} conditions use only their own mapping sets; "
          f"{cluster_note}; long s is never X+ː")

    # 2. Chunks: same sentence groups for all conditions, sized on the longest one.
    lengths = [max(len(s[c]) for c in conditions) for s in sentences]
    chunks = make_chunks(lengths, settings.min_tokens, settings.max_tokens)
    sizes = [chunk_size(ch, lengths) for ch in chunks]
    print(f"{len(sentences)} sentences -> {len(chunks)} chunks of {sizes} tokens (longest condition)")

    # 3. Synthesize.
    print("Loading Kokoro...")
    synth = Synthesizer(settings.voice, settings.speed, settings.seed, settings.alignment_lag_ms)
    results = {}
    for n, cond in enumerate(conditions, start=1):
        print(f"[{n}/{len(conditions)}] {cond}")
        cond_dir = out_dir / cond
        (cond_dir / "sentences").mkdir(parents=True)
        pieces, offset = [], 0
        sent_meta, chunk_meta = [None] * len(sentences), []
        phoneme_rows = []
        for c, chunk in enumerate(chunks):
            chunk_ipa = " ".join(sentences[i][cond] for i in chunk)
            style_length = len(" ".join(sentences[i][ref] for i in chunk))
            audio, edges = synth.synthesize(chunk_ipa, style_length)
            pieces.append(audio)

            first_char = 0
            for k, i in enumerate(chunk):
                ipa = sentences[i][cond]
                is_first, is_last = k == 0, k == len(chunk) - 1
                # A clip runs from its first phoneme to the start of the next
                # sentence (so it keeps the pause); chunk edges are the chunk ends.
                clip_start = 0 if is_first else int(edges[first_char + 1])
                clip_end = len(audio) if is_last else int(edges[first_char + len(ipa) + 2])
                clip = f"sentences/s{i + 1:02d}.wav"
                sf.write(cond_dir / clip, audio[clip_start:clip_end], SAMPLE_RATE, subtype="PCM_16")

                starts = [int(edges[first_char + j + 1]) for j in range(len(ipa))]
                ends = [int(edges[first_char + j + 2]) for j in range(len(ipa))]
                for j, symbol in enumerate(ipa):
                    phoneme_rows.append([i + 1, j, symbol, (offset + starts[j]) / SAMPLE_RATE,
                                         (offset + ends[j]) / SAMPLE_RATE, (starts[j] - clip_start) / SAMPLE_RATE])
                sent_meta[i] = {
                    "sentence": i + 1,
                    "source_line": source_line[i],
                    "chunk": c + 1,
                    "reference_ipa": sentences[i][ref],
                    "ipa": ipa,
                    "tokens": len(ipa),
                    "audio": clip,
                    "start_s": round((offset + clip_start) / SAMPLE_RATE, 4),
                    "end_s": round((offset + clip_end) / SAMPLE_RATE, 4),
                    "duration_s": round((clip_end - clip_start) / SAMPLE_RATE, 4),
                    # start of each IPA character, in seconds from the start of full.wav
                    "phoneme_starts_s": [round((offset + t) / SAMPLE_RATE, 4) for t in starts],
                    "speech_end_s": round((offset + ends[-1]) / SAMPLE_RATE, 4),
                    "changes": [],
                    "unchanged_source_positions": changes[cond][i]["unchanged"],
                }
                for ch in changes[cond][i]["changes"]:
                    d = ch.as_dict()
                    d["start_s"] = round((offset + starts[ch.start]) / SAMPLE_RATE, 4)
                    d["end_s"] = round((offset + ends[ch.end - 1]) / SAMPLE_RATE, 4)
                    sent_meta[i]["changes"].append(d)
                first_char += len(ipa) + 1

            chunk_meta.append({"chunk": c + 1, "sentences": [i + 1 for i in chunk], "tokens": len(chunk_ipa),
                               "tokens_longest_condition": sizes[c], "style_length": style_length,
                               "start_s": round(offset / SAMPLE_RATE, 4),
                               "end_s": round((offset + len(audio)) / SAMPLE_RATE, 4)})
            offset += len(audio)

        full = np.concatenate(pieces)
        sf.write(cond_dir / "full.wav", full, SAMPLE_RATE, subtype="PCM_16")

        with open(cond_dir / "phonemes.tsv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["sentence", "index", "symbol", "start_s", "end_s", "start_in_clip_s"])
            w.writerows([r[:3] + [f"{x:.4f}" for x in r[3:]] for r in phoneme_rows])
        with open(cond_dir / "changes.tsv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(["sentence", "word", "reference_word", "condition_word", "source", "target",
                        "set", "cluster", "start_s", "end_s"])
            for s in sent_meta:
                for d in s["changes"]:
                    word = s["reference_ipa"][:d["ref_start"]].count(" ")
                    w.writerow([s["sentence"], word + 1, s["reference_ipa"].split(" ")[word],
                                s["ipa"].split(" ")[word], d["source"], d["target"], d["set"],
                                d["cluster"], f"{d['start_s']:.4f}", f"{d['end_s']:.4f}"])

        meta = {
            "condition": cond,
            "story": settings.story,
            "allowed_sets": settings.conditions[cond],
            "voice": settings.voice, "speed": settings.speed, "seed": settings.seed,
            "sample_rate": SAMPLE_RATE, "alignment_lag_ms": settings.alignment_lag_ms,
            "audio": "full.wav",
            "duration_s": round(len(full) / SAMPLE_RATE, 4),
            "sha256": sha256(cond_dir / "full.wav"),
            "summary": summarise(changes[cond], [s[ref] for s in sentences], settings.mappings),
            "removed_symbols": removed[cond],
            "chunks": chunk_meta,
            "sentences": sent_meta,
        }
        (cond_dir / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        results[cond] = meta
        print(f"  {meta['duration_s']:.1f} s, {sum(meta['summary']['per_set'].values())} replaced phonemes")
        print(f"  geminates: {meta['summary']['geminates']}; left unchanged: "
              f"{meta['summary']['unchanged_source_phonemes'] or 'none'}")

    # 4. Run-level metadata and the HTML page.
    run = {
        "name": settings.name,
        "story": settings.story,
        "data_dir": str(settings.data_dir),
        "sentences_used": f"1-{n_used} of {n_total}",
        "fraction": settings.fraction,
        "reference": ref,
        "conditions": settings.conditions,
        "mappings": settings.mappings,
        "allowed_clusters": settings.allowed_clusters,
        "voice": settings.voice, "speed": settings.speed, "seed": settings.seed,
        "min_tokens": settings.min_tokens, "max_tokens": settings.max_tokens,
        "chunks": [{"chunk": c + 1, "sentences": [i + 1 for i in ch], "tokens_longest_condition": sizes[c]}
                   for c, ch in enumerate(chunks)],
        "sample_rate": SAMPLE_RATE,
        "alignment_lag_ms": settings.alignment_lag_ms,
        "alignment_lag_samples": synth.lag,
        "model": {"repo": REPO_ID, "revision": model_revision()},
        "software": {"python": platform.python_version(), "platform": platform.platform(),
                     **{p: version(p) for p in ["torch", "kokoro", "numpy", "soundfile"]}},
        "outputs": {c: {"duration_s": results[c]["duration_s"], "sha256": results[c]["sha256"]}
                    for c in conditions},
    }
    (out_dir / "run.json").write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(out_dir / "index.html", run, results, out_dir)
    print(f"Done. Open {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
