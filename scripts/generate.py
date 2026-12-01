"""Generate every variant for one settings file and build the HTML report.

Usage:
    python scripts/generate.py data/example.toml

Output (in outputs/<name>/):
    index.html          open this in a browser (audio built in, works on its own)
    results.json        the same data, with paths to the .wav files
    audio/sNN_vK.wav    sentence NN, variant K   (K=0 is the original)
    audio/full_vK.wav   the whole text, variant K
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so Python finds the phoneme_lab package
sys.stdout.reconfigure(encoding="utf-8")  # IPA symbols in the Windows terminal

from phoneme_lab.chunking import make_chunks, split_clauses, split_sentences  # noqa: E402
from phoneme_lab.config import Settings, load_settings  # noqa: E402
from phoneme_lab.phonemes import ItalianG2P, check_symbols, load_vocab, substitute  # noqa: E402
from phoneme_lab.report import write_report  # noqa: E402
from phoneme_lab.synth import SAMPLE_RATE, Synthesizer  # noqa: E402


def make_versions(ipa: str, settings: Settings) -> list[dict]:
    """The IPA of one sentence for every variant (same order as settings.variants)."""
    versions = []
    for variant in settings.variants:
        if variant.source is None:
            versions.append({"ipa": ipa, "source_spans": [], "target_spans": []})
        else:
            new_ipa, source_spans, target_spans = substitute(ipa, variant.source, variant.target, variant.extra)
            versions.append({"ipa": new_ipa, "source_spans": source_spans, "target_spans": target_spans})
    return versions


def longest(versions: list[dict]) -> int:
    """Token count of the longest version (a replacement like p → pʰ adds tokens)."""
    return max(len(v["ipa"]) for v in versions)


def phonemize(settings: Settings, g2p: ItalianG2P) -> list[dict]:
    """Split the text into sentences and convert each one to IPA (all variants)."""
    sentences = []
    for sentence in split_sentences(settings.text):
        parts = [sentence]
        if longest(make_versions(g2p(sentence), settings)) > settings.max_tokens:
            parts = split_clauses(sentence)  # too long: split at , ; :
        for part in parts:
            ipa = g2p(part)
            versions = make_versions(ipa, settings)
            if longest(versions) > settings.max_tokens:
                raise ValueError(f"This part is longer than {settings.max_tokens} tokens even "
                                 f"after splitting at commas; please shorten it:\n  {part}")
            sentences.append({"text": part, "ipa": ipa, "versions": versions})
    return sentences


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("settings", help="path to a .toml settings file, e.g. data/example.toml")
    args = parser.parse_args()

    settings = load_settings(args.settings)
    out_dir = ROOT / "outputs" / settings.name
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for old in audio_dir.glob("*.wav"):  # remove audio from an earlier run
        old.unlink()

    # 1. Text -> IPA, and check that every replacement is pronounceable.
    print("Converting text to IPA...")
    vocab = load_vocab()
    g2p = ItalianG2P(vocab)
    for variant in settings.variants[1:]:
        check_symbols(variant.target, vocab, f"Replacement for {variant.source!r}")
    sentences = phonemize(settings, g2p)

    for v, variant in enumerate(settings.variants[1:], start=1):
        if not any(s["versions"][v]["source_spans"] for s in sentences):
            print(f"  warning: {variant.source!r} never occurs in the IPA, "
                  f"so '{variant.label}' will sound like the original.")

    # 2. Group sentences into chunks of min_tokens..max_tokens.
    lengths = [longest(s["versions"]) for s in sentences]
    chunks = make_chunks(lengths, settings.min_tokens, settings.max_tokens)
    chunk_tokens = [sum(lengths[i] for i in chunk) + len(chunk) - 1 for chunk in chunks]
    for c, chunk in enumerate(chunks):
        for i in chunk:
            sentences[i]["chunk"] = c
    print(f"{len(sentences)} sentences -> {len(chunks)} chunks of {chunk_tokens} tokens (longest variant)")

    # 3. Synthesize every chunk for every variant, then cut it into sentences.
    print("Loading Kokoro...")
    synth = Synthesizer(g2p.load_voice(settings.voice), settings.speed, settings.seed)
    full_audio_files = []
    for v, variant in enumerate(settings.variants):
        print(f"[{v + 1}/{len(settings.variants)}] {variant.label}")
        full_audio = []
        for chunk in chunks:
            chunk_ipa = " ".join(sentences[i]["versions"][v]["ipa"] for i in chunk)
            original_length = len(" ".join(sentences[i]["ipa"] for i in chunk))
            audio, edges = synth.synthesize(chunk_ipa, style_length=original_length)
            full_audio.append(audio)

            # Cut the chunk into one clip per sentence, using the predicted
            # start of each IPA character (edges[j + 1] = start of character j).
            first_char = 0
            for k, i in enumerate(chunk):
                version = sentences[i]["versions"][v]
                n_chars = len(version["ipa"])
                is_first, is_last = k == 0, k == len(chunk) - 1
                clip_start = 0 if is_first else edges[first_char + 1]
                # the clip includes the space (pause) after the sentence
                clip_end = len(audio) if is_last else edges[first_char + n_chars + 2]

                file_name = f"audio/s{i + 1:02d}_v{v}.wav"
                sf.write(out_dir / file_name, audio[clip_start:clip_end], SAMPLE_RATE)
                version["audio"] = file_name
                version["times"] = [round(float(edges[first_char + j + 1] - clip_start) / SAMPLE_RATE, 3)
                                    for j in range(n_chars)]
                first_char += n_chars + 1

        file_name = f"audio/full_v{v}.wav"
        sf.write(out_dir / file_name, np.concatenate(full_audio), SAMPLE_RATE)
        full_audio_files.append(file_name)

    # 4. HTML report + the same data as JSON (used by scripts/analyze_cues.py).
    results = {
        "voice": settings.voice,
        "speed": settings.speed,
        "seed": settings.seed,
        "variants": [{"label": v.label, "source": v.source, "target": v.target, "also": v.extra}
                     for v in settings.variants],
        "chunks": [{"sentences": chunk, "tokens": n} for chunk, n in zip(chunks, chunk_tokens)],
        "sentences": sentences,
        "full_audio": full_audio_files,
    }
    (out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    write_report(out_dir / "index.html", f"Kokoro Phoneme Lab: {settings.name}", results)
    print(f"Done. Open {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()
