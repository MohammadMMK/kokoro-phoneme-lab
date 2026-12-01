# Kokoro full-run stimuli

Reads Italian stories aloud with [Kokoro TTS](https://huggingface.co/hexgrad/Kokoro-82M)
in several **phoneme-manipulated conditions**, where three phonemes (s, t, k) are replaced
at the same time. The IPA input is already manipulated; this project checks it, synthesizes
it deterministically, and saves audio, metadata and one HTML page per run.

## Conditions

The three source phonemes are replaced by one of three **mapping sets**:

| set | s → | t → | k → | long s (sː) → | long t (tː) → | long k (kː) → |
|---|---|---|---|---|---|---|
| 1 | θ | ʦ | x | θθ | ʦː | xː |
| 2 | ʒ | tʰ | ɡ | ʒː | tʰː | ɡː |
| 3 | z | ɖ | kʰ | zː | ɖː | kʰː |

| condition | uses |
|---|---|
| `consistent_1` | set 1 everywhere |
| `consistent_2` | set 2 everywhere |
| `consistent_3` | set 3 everywhere |
| `inconsistent` | a random set per phoneme, **except** that a long consonant is one phoneme with one set, and an s+t / s+k cluster always takes both phonemes from one set: only `θʦ ʒtʰ zɖ` and `θx ʒɡ zkʰ` |

**Long consonants.** The input writes them with `ː` (`sː tː kː`).
Kokoro's own phonemizer writes long s as one symbol `S` (espeak's `s^s`, mapped by misaki);
the script reads an `S` as `sː`. Long s has its own entry in `[mappings]` because θ is doubled
(`θθ`, never `θː`), while ʒ and z keep the length mark. The run stops if a long s is written
any other way (`θː`, or two sets such as `θʒ`). Kokoro's `T` is the English flap, not a long t.
Each run prints, and saves in `metadata.json` (`summary.geminates`), how every long consonant
was realised, and the phonemes left unchanged (should be none).

## Setup

```bash
conda env create -f environment.yml     # or reuse an existing kokoro-lab env
conda activate kokoro-lab
```

The first run downloads the model (~330 MB) and the voice from Hugging Face.

## Run

```bash
python scripts/generate.py configs/story_1_p1_im_nicola.toml
python scripts/check_reproducibility.py configs/story_1_p1_im_nicola.toml   # optional
python scripts/check_alignment.py configs/story_1_p1_im_nicola.toml         # optional
```

| config | text | voice | speed | timing lag |
|---|---|---|---|---|
| `story_1_p1_im_nicola.toml` | all of story_1_p1 | im_nicola | 0.85 | 52.5 ms |
| `story_1_p1_if_sara.toml` | all of story_1_p1 | if_sara | 0.8 | 62.5 ms |
| `story_1_p1_half.toml` | first half of story_1_p1 | im_nicola | 0.85 | 52.5 ms |

All use seed 42. For another story or part, copy a file and change `name`, `story` and
`fraction` (`0.5` = the first half).

## Input

`data/ipa/<condition>/<story>.txt`, one sentence per line, in Kokoro's IPA.
`original/` is the unmanipulated reference. It is not synthesized. It is used to:

- find every replaced phoneme and its set (for the metadata and the highlighting),
- **check the input**: the run stops if a condition differs from the reference in
  anything other than an allowed replacement, uses a set it should not, or has a
  long s written the wrong way, or an s+t / s+k cluster outside `allowed_clusters`,
- choose the voice style vector (see below).

Symbols Kokoro does not know are removed, with a note (Kokoro would skip them anyway).
Currently this is only the apostrophe in `pˈo'` (story_1_p3, story_2_p2).

## Output

```
outputs/<name>/
  index.html                     all conditions on one page, audio built in (FLAC, lossless)
  run.json                       settings, sentences used, chunks, model revision, versions, hashes
  <condition>/full.wav           the whole text (24 kHz, 16-bit)
  <condition>/sentences/sNN.wav  one clip per sentence, cut from the same audio
  <condition>/metadata.json      chunks; per sentence: IPA, times, every replacement with set and times
  <condition>/phonemes.tsv       one row per phoneme: start/end in full.wav, start in the sentence clip
  <condition>/changes.tsv        one row per replaced phoneme: word, source, target, set, cluster, times
```

On the page you can switch condition (it stays on the same sentence), play the whole
text or one sentence, and follow the phoneme being spoken. Replacements are coloured by set.

## How it works

### Chunks

Kokoro reads at most 510 tokens at once (one IPA symbol = one token). Sentences are
grouped into chunks of **100–250 tokens** that always start and end at a sentence
boundary: sentences are added until the next one would go over 250. A sentence longer
than 250 tokens would be split at `,` `;` `:` (at the same word in every condition).
Sizes are measured on the **longest** condition (`tʰ`, `kʰ` add a token), so every
condition uses exactly the same chunks. Most sentences here are 110–190 tokens, so
most chunks hold one sentence.

### Same voice in every condition

Kokoro picks a voice style vector by input length, so a longer condition would get a
slightly different voice. Every condition uses the style vector of the **reference**
chunk's length, so conditions differ only in their phonemes.

### Reproducibility

Kokoro's randomness is in its vocoder (random phase and noise). `stimuli/synth.py` resets
`torch.manual_seed(seed)` before **every** chunk, and runs the model in eval mode.
Same settings on the same machine and package versions give bit-identical `.wav` files
(the SHA-256 of each `full.wav` is in `run.json`). `check_reproducibility.py` re-synthesizes
the first chunk of each condition with a fresh model and compares it with the saved audio.

### Phoneme timing (duration mismatch)

Kokoro's predicted durations run behind the audio: each sound starts earlier than the
summed durations say. All phoneme times are shifted earlier by `alignment_lag_ms`.
The earlier phoneme lab measured 62.5 ms at speed 0.8 and 1.0. For `im_nicola` at 0.85,
`check_alignment.py` found the best fit 10 ms later in all four conditions, so this run
uses **52.5 ms**. Measure again when you change voice or speed: the script's best shift
should be about 0 ms. Durations come in 25 ms steps, so the times are approximate at that scale.

## Files

| file | what |
|---|---|
| `stimuli/config.py` | read the settings |
| `stimuli/conditions.py` | read the IPA, align with the reference, find replacements and clusters |
| `stimuli/chunking.py` | group sentences into chunks |
| `stimuli/synth.py` | deterministic synthesis from IPA, phoneme times |
| `stimuli/report.py`, `report_template.html` | the HTML page |
| `scripts/generate.py` | the main script |
| `scripts/check_reproducibility.py`, `scripts/check_alignment.py` | checks |
