# Kokoro Phoneme Lab

Hear what Italian sounds like when one phoneme is swapped for another.

You give an Italian text and rules such as *replace `p` with `β`, `ɸ`, `pʰ` or `pʲ`*.
The lab converts the text to IPA, applies each replacement, and has the
[Kokoro TTS](https://huggingface.co/hexgrad/Kokoro-82M) model read every version aloud.
The result is an HTML page where you can, for each sentence:

- read the text, the original IPA and the changed IPA (changes highlighted),
- switch between the original and each replacement with one click and listen,
- follow the phoneme being spoken (highlighted in blue while the audio plays).

The same settings always give the same audio, bit for bit (see [Reproducibility](#reproducibility)).

## Setup

You need [conda](https://docs.conda.io/) (Anaconda or Miniconda). `environment.yml`
creates the environment `kokoro-lab` with Python 3.12 and all packages; Kokoro does
not support Python 3.13+ yet. espeak-ng, which converts text to IPA, comes bundled
with the Python packages.

```bash
conda env create -f environment.yml
conda activate kokoro-lab
```

Activate it (`conda activate kokoro-lab`) before running any script.
After a change to `environment.yml`, update with `conda env update -f environment.yml --prune`.

The first run downloads the model (about 330 MB) and the voice from Hugging Face.

## Quick start

```bash
python scripts/generate.py data/example.toml
```

Then open `outputs/example/index.html` in your browser.
The example (8 sentences, 7 versions) takes about 2 minutes on a laptop CPU.

## Your own experiment

1. Copy `data/example.toml` to, say, `data/my_test.toml`.
2. Edit the text and the substitutions (see below).
3. To see the IPA of your text and which symbols Kokoro can pronounce, run:
   ```bash
   python scripts/show_phonemes.py data/my_test.toml
   ```
4. Run `python scripts/generate.py data/my_test.toml` and open `outputs/my_test/index.html`.

### The settings file

```toml
voice = "if_sara"   # "if_sara" (female) or "im_nicola" (male)
speed = 1.0         # 1.0 = normal speed
seed  = 42          # same seed + same settings = identical audio

min_tokens = 100    # chunk size limits (see "Chunking"); these are the defaults
max_tokens = 250

text = """
Il piccolo Pietro aspettava il treno per Padova.
...
"""

[[substitutions]]          # one block per phoneme you want to replace
from = "p"
to = ["β", "ɸ", "pʰ", "pʲ"]  # each item = one version of the audio

[[substitutions]]
from = "r"
to = ["ɾ", "ʁ"]
```

This file gives 7 versions: the original, 4 for `p` and 2 for `r`.
Each version changes **one** phoneme everywhere in the text.

Tips:

- Write `from` and `to` in IPA exactly as `show_phonemes.py` prints it.
  In this Kokoro IPA, long consonants use `ː` (`pːikːolo`), affricates are
  single symbols (`ʦ ʣ ʧ ʤ`), and a long *s* is written `S`.
- `from` can be several symbols, for example `"kː"` or `"ˈa"`.
- `from` can also be a list, to change several phonemes **together** in the same
  version: `from = ["e", "ɛ"]` with `to = ["ø", "ə"]` gives 2 versions
  (`e, ɛ → ø` and `e, ɛ → ə`), not 4.
- A long s is the single symbol `S`, so `from = "s"` does **not** change it.
  Add `double_long_s = true` to the block to replace each `S` with the
  replacement written twice in the same version (`s → θ` and `S → θθ`).
  Long t and k are written `tː` / `kː` and need their own block if you want them changed.
- `to` may only use symbols from Kokoro's vocabulary. If it doesn't, the script stops with an error.
  It also warns when `from` never appears in your text.

## Output

```
outputs/<settings file name>/
  index.html          the interactive page, audio included (works on its own)
  results.json        the same data as the page (IPA, phoneme times, audio files)
  audio/s03_v2.wav    sentence 3, version 2   (v0 = original, then in settings order)
  audio/full_v2.wav   the whole text, version 2
  cues/               acoustic analysis, if you run analyze_cues.py (see below)
```

Earlier audio in that folder is deleted each time you run the script.

`index.html` has all audio built in, as lossless FLAC (the same samples as the `.wav` files).
You can send or move that one file. It is about 14 MB for the example (8 sentences × 7 versions)
and grows with text length × number of versions. The `.wav` files are kept for listening
elsewhere and for the acoustic analysis.

## Acoustic analysis

`scripts/analyze_cues.py` measures one acoustic cue per pair of versions with
Praat (through the `parselmouth` package) and plots the results:

| Pair | Cue | Why this cue |
|---|---|---|
| ɸ vs f | spectral centre of gravity of the frication (Hz) | both are voiceless labial fricatives; place (bilabial vs labiodental) shows up in the noise spectrum |
| pᵝ vs b | voicing during the consonant (% of time with glottal pulses) | voiceless vs voiced is the main contrast |
| pʰ vs p | voice onset time, burst → first glottal pulse (ms) | aspiration = long VOT |

```bash
python scripts/generate.py data/subs-p.toml       # the settings must include ɸ pʰ pᵝ f b
python scripts/analyze_cues.py data/subs-p.toml
```

Each occurrence of `p` in the text is one **trial**. The same position is
measured in both versions, so a trial's difference compares the two sounds in
exactly the same context. Output in `outputs/<name>/cues/`:

- `trials.csv`: one row per trial, with the IPA word (`[p]ˈasta`), the following sound and the word position.
- `summary.csv`: the mean difference with a 95% CI (bootstrap), overall and per context.
- `cues.png`: top row, one line per trial from A to B, plus the means. Bottom row, the difference per trial,
  grouped by the following sound, with the overall mean.

To compare other pairs, edit the `COMPARISONS` list at the top of the script.
The three measurement functions are in `phoneme_lab/acoustics.py`.

The measurements use the phoneme times from Kokoro (25 ms steps), not a manual
segmentation. To check that these times match the audio, run
`python scripts/check_alignment.py data/subs-p.toml` (see [Phoneme timing](#phoneme-timing)).

## How it works

```
text ──► sentences ──► IPA (espeak-ng) ──► replacements ──► chunks ──► Kokoro ──► cut into sentences ──► HTML
```

| Step | File |
|---|---|
| Read the settings | `phoneme_lab/config.py` |
| Text → IPA, vocabulary, replacement | `phoneme_lab/phonemes.py` |
| Split into sentences, group into chunks | `phoneme_lab/chunking.py` |
| Deterministic synthesis | `phoneme_lab/synth.py` |
| HTML page (template + data) | `phoneme_lab/report.py`, `phoneme_lab/report_template.html` |
| Main script tying it together | `scripts/generate.py` |
| Praat measurements (optional) | `phoneme_lab/acoustics.py`, `scripts/analyze_cues.py` |

### Chunking

Kokoro reads at most 510 tokens at once, and every IPA symbol (including
space, stress `ˈ` and length `ː`) is one token. The lab groups whole
sentences into chunks of **100–250 tokens**:

- Sentences are added to a chunk until the next one would go over 250.
- A short last chunk is merged into the previous one if it fits.
- Sizes are measured on the **longest** version (`p → pʰ` adds a token per `p`),
  so all versions share the same chunks.
- A single sentence longer than 250 tokens is split at `,` `;` `:`.
- A chunk can be under 100 only when the text doesn't allow more (for example, a very short text).
  The script prints a note when this happens.

Each chunk is synthesized in one go, which sounds more natural than one sentence at a time.
Kokoro also reports how long each phoneme lasts. The lab uses those durations
to cut the chunk audio into one clip per sentence, and the page uses them for the blue highlight.

### Phoneme timing

The predicted durations run about **62.5 ms (2.5 frames) behind** the audio:
each sound starts earlier than its duration says. Kokoro's own timestamp code
subtracts 3 frames for the same reason. `phoneme_lab/synth.py` corrects all times by
`ALIGNMENT_LAG = 1500` samples. We measured this value for both Italian voices
at speed 0.8 and 1.0. It is the shift at which vowels come out most voiced and
voiceless consonants least voiced. `scripts/check_alignment.py` repeats the
test on your output; its best "separation" should be at a shift of about 0 ms.

### Reproducibility

Kokoro has no diffusion step. Its randomness is in the last stage, the
**iSTFTNet vocoder** (`kokoro/istftnet.py`). The vocoder builds its excitation
signal from a random starting phase (`torch.rand`) and Gaussian noise
(`torch.randn`). Without a fixed seed, two runs of the same sentence differ.

`phoneme_lab/synth.py` fixes this as follows:

1. It resets the random generator with `torch.manual_seed(seed)` right before
   **every** chunk. A chunk's audio then doesn't depend on what was generated before it.
2. It runs the model in eval mode, so dropout is off.
3. It gives every version of a chunk the **same voice style vector**. Kokoro
   normally picks the style by input length, so `p → pʰ` (longer) would
   otherwise get a slightly different voice. With the same style vector,
   the versions differ only in the phonemes.

To check it yourself:

```bash
python scripts/check_reproducibility.py
```

This prints `identical = True` with the seed and `False` without it.
Running `generate.py` twice gives byte-identical `.wav` files.
Results are guaranteed identical on the same machine with the same package versions.
Another CPU, a GPU, or another PyTorch version may change the numbers very slightly.

## Good to know

- Kokoro was trained on real speech, so phonemes Italian doesn't use (such as `pʰ`)
  may come out weak or blended with a nearby sound. That is part of what you can explore here.
- The model reads a whole chunk at once, so the surrounding sentences can slightly
  affect how a sentence sounds.
- Symbols that espeak-ng produces but Kokoro doesn't know are dropped, with a note.
  Kokoro would skip them anyway.
