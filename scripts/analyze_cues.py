"""Measure acoustic cues for pairs of versions and plot the differences.

Every occurrence of the replaced phoneme is one TRIAL (one context). For each
trial the same position is measured in both versions of a pair, so the
difference (B - A) compares the two sounds in exactly the same context.

Usage (run generate.py on the same settings file first):
    python scripts/analyze_cues.py data/subs-p.toml

Output (in outputs/<name>/cues/):
    trials.csv    one row per comparison x trial
    summary.csv   mean difference with 95% CI, overall and per context type
    cues.png      the plot
"""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf

matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so Python finds the phoneme_lab package
sys.stdout.reconfigure(encoding="utf-8")  # IPA symbols in the Windows terminal

from phoneme_lab.acoustics import centre_of_gravity, voicing_percent, vot  # noqa: E402
from phoneme_lab.config import load_settings  # noqa: E402

# What to compare: (version A, version B, cue, cue name, unit).
# A and B are the phonemes as written in the settings file; the phoneme in
# "from" (here "p") means the original version.
COMPARISONS = [
    ("ɸ", "f", centre_of_gravity, "Spectral centre of gravity", "Hz"),
    ("pᵝ", "b", voicing_percent, "Voicing during the consonant", "%"),
    ("pʰ", "p", vot, "Voice onset time (VOT)", "ms"),
]
# Trials are grouped by the sound that FOLLOWS the phoneme (it shapes release,
# aspiration and formant transitions). Word position is saved in the CSV too.
CONTEXTS = ["+ stressed vowel", "+ unstressed vowel", "+ consonant"]
STRESS = "ˈˌ"
VOWELS = set("aeiouɛɔəɪʊ")

# Colours (validated categorical slots 1-2) and text inks.
COLOR_A, COLOR_B = "#257de0", "#f47230"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


# ---- Finding the trials ------------------------------------------------------

def find_version(variants: list[dict], phoneme: str) -> int:
    """Index of the version that contains `phoneme` (0 = the original)."""
    for i, v in enumerate(variants):
        if v["target"] == phoneme:
            return i
    if any(v["source"] == phoneme for v in variants):
        return 0
    raise SystemExit(f"No version with {phoneme!r}. Add it to `to` in the settings file "
                     "and run scripts/generate.py again.")


def position(ipa: str, start: int, end: int) -> str:
    """Where the phoneme is in the word: word-initial, word-medial or geminate."""
    if ipa[end:end + 1] == "ː":
        return "geminate"
    if start == 0 or ipa[start - 1] == " ":
        return "word-initial"
    return "word-medial"


def following(ipa: str, start: int, end: int) -> str:
    """What comes after the phoneme: a stressed vowel, an unstressed vowel or a consonant."""
    rest = ipa[end:].lstrip("ː")
    if rest[:1] in STRESS:
        return "+ stressed vowel"
    if rest[:1] in VOWELS:
        return "+ unstressed vowel"
    return "+ consonant"


def ipa_word(ipa: str, start: int, end: int) -> str:
    """The IPA word around the phoneme, with the phoneme in brackets: [p]ˈasta."""
    left = ipa.rfind(" ", 0, start) + 1
    right = ipa.find(" ", end)
    right = len(ipa) if right == -1 else right
    return f"{ipa[left:start]}[{ipa[start:end]}]{ipa[end:right]}"


def interval(version: dict, span: list[int], clip_duration: float) -> tuple[float, float]:
    """Start and end time (s) of the phoneme at `span`; a following ː belongs to it."""
    a, b = span
    while b < len(version["ipa"]) and version["ipa"][b] == "ː":
        b += 1
    times = version["times"]
    return times[a], (times[b] if b < len(times) else clip_duration)


def measure_trials(results: dict, out_dir: Path, a: str, b: str, cue) -> list[dict]:
    va, vb = find_version(results["variants"], a), find_version(results["variants"], b)
    substituted = va if va != 0 else vb  # its source_spans locate the trials in the original
    rows = []
    for s_index, sentence in enumerate(results["sentences"]):
        source_spans = sentence["versions"][substituted]["source_spans"]
        for k, (s0, s1) in enumerate(source_spans):
            values = []
            for v in (va, vb):
                version = sentence["versions"][v]
                spans = source_spans if v == 0 else version["target_spans"]
                path = str(out_dir / version["audio"])
                start, end = interval(version, spans[k], sf.info(path).duration)
                values.append(cue(path, start, end))
            rows.append({
                "sentence": s_index + 1, "trial": k + 1,
                "word": ipa_word(sentence["ipa"], s0, s1),
                "context": following(sentence["ipa"], s0, s1),
                "position": position(sentence["ipa"], s0, s1),
                "A": a, "B": b, "value_A": values[0], "value_B": values[1],
                "difference": values[1] - values[0],
            })
    return rows


# ---- Statistics ----------------------------------------------------------------

def mean_ci(values, n_boot: int = 10_000, seed: int = 0):
    """Mean and 95% bootstrap confidence interval (seeded, so it is reproducible)."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(values, size=(n_boot, len(values))).mean(axis=1)
    return values.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5)


def summarize(name: str, unit: str, rows: list[dict]) -> list[dict]:
    out = []
    for context in ["all"] + CONTEXTS:
        diffs = [r["difference"] for r in rows if context == "all" or r["context"] == context]
        if not diffs:
            continue
        mean, low, high = mean_ci(diffs)
        out.append({
            "comparison": f"{rows[0]['B']} − {rows[0]['A']}", "cue": name, "unit": unit,
            "context": context, "n": len(diffs),
            "mean_A": np.mean([r["value_A"] for r in rows if context == "all" or r["context"] == context]),
            "mean_B": np.mean([r["value_B"] for r in rows if context == "all" or r["context"] == context]),
            "mean_difference": mean, "ci_low": low, "ci_high": high,
            "percent_B_greater": 100 * np.mean(np.array(diffs) > 0),
        })
    return out


# ---- Plot ------------------------------------------------------------------------

def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot(all_rows: list[list[dict]], summaries: list[list[dict]], path: Path, title: str):
    fig, axes = plt.subplots(2, len(COMPARISONS), figsize=(5 * len(COMPARISONS), 9),
                             gridspec_kw={"height_ratios": [1.15, 1]})
    fig.suptitle(title, x=0.01, ha="left", fontsize=14, color=INK, fontweight="bold")
    rng = np.random.default_rng(0)  # jitter for the dots; seeded so the plot is reproducible

    for col, ((a, b, _, name, unit), rows, summary) in enumerate(zip(COMPARISONS, all_rows, summaries)):
        top, bottom = axes[0, col], axes[1, col]
        A = np.array([r["value_A"] for r in rows])
        B = np.array([r["value_B"] for r in rows])
        overall = summary[0]

        # Top: each trial is a line from its A value to its B value.
        for ya, yb in zip(A, B):
            top.plot([0, 1], [ya, yb], color="#b5b5b5", linewidth=0.8, alpha=0.6, zorder=1)
        top.scatter(np.zeros_like(A), A, s=12, color=COLOR_A, alpha=0.5, linewidths=0, zorder=2)
        top.scatter(np.ones_like(B), B, s=12, color=COLOR_B, alpha=0.5, linewidths=0, zorder=2)
        for x, values, color in ((-0.12, A, COLOR_A), (1.12, B, COLOR_B)):
            mean, low, high = mean_ci(values)
            top.errorbar(x, mean, yerr=[[mean - low], [high - mean]], fmt="o", color=color,
                         markersize=8, markeredgecolor="white", markeredgewidth=2,
                         elinewidth=2, capsize=0, zorder=3)
            top.annotate(f"{mean:.0f}", (x, mean), xytext=(-10 if x < 0.5 else 10, 0),
                         textcoords="offset points", ha="right" if x < 0.5 else "left",
                         va="center", fontsize=9, color=INK)
        top.set_xticks([0, 1], [a, b], fontsize=15, color=INK)
        top.set_xlim(-0.5, 1.5)
        top.set_title(f"{name}\n{a} vs {b}  ({len(rows)} trials)", loc="left", fontsize=11, color=INK)
        top.set_ylabel(unit, color=INK_2)
        style(top)

        # Bottom: difference B − A per trial, grouped by context type.
        bottom.axhline(0, color=INK_2, linewidth=1)
        bottom.axhspan(overall["ci_low"], overall["ci_high"], color=COLOR_B, alpha=0.12, linewidth=0)
        bottom.axhline(overall["mean_difference"], color=COLOR_B, linewidth=2)
        for x, context in enumerate(CONTEXTS):
            diffs = np.array([r["difference"] for r in rows if r["context"] == context])
            if len(diffs) == 0:
                continue
            bottom.scatter(x + rng.uniform(-0.18, 0.18, len(diffs)), diffs, s=14,
                           color=INK_2, alpha=0.7, linewidths=0, zorder=2)
            bottom.plot([x - 0.28, x + 0.28], [diffs.mean()] * 2, color=INK, linewidth=2, zorder=3)
        bottom.set_xticks(range(len(CONTEXTS)),
                          [f"{c}\n(n={sum(r['context'] == c for r in rows)})" for c in CONTEXTS])
        bottom.set_xlim(-0.6, len(CONTEXTS) - 0.4)
        bottom.set_title(f"Difference per trial: {b} − {a}\n"
                         f"mean {overall['mean_difference']:+.0f} {unit}, "
                         f"95% CI [{overall['ci_low']:.0f}, {overall['ci_high']:.0f}]",
                         loc="left", fontsize=11, color=INK)
        bottom.set_ylabel(unit, color=INK_2)
        style(bottom)

    fig.text(0.01, 0.005, "Top: one grey line per trial (same word, same position); big dots = mean with 95% CI.  "
             "Bottom: grey dots = trials, black bar = context mean, orange line/band = overall mean and 95% CI.",
             fontsize=8.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=150)


# ---- Main ------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict]):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: opens fine in Excel
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    settings = load_settings(sys.argv[1])
    out_dir = ROOT / "outputs" / settings.name
    results_file = out_dir / "results.json"
    if not results_file.exists():
        raise SystemExit(f"{results_file} not found. Run scripts/generate.py {sys.argv[1]} first.")
    results = json.loads(results_file.read_text(encoding="utf-8"))
    cue_dir = out_dir / "cues"
    cue_dir.mkdir(exist_ok=True)

    all_rows, summaries = [], []
    for a, b, cue, name, unit in COMPARISONS:
        print(f"Measuring {name}: {a} vs {b}")
        rows = measure_trials(results, out_dir, a, b, cue)
        for row in rows:
            row["comparison"] = f"{b} − {a}"
            row["cue"] = name
            row["unit"] = unit
        all_rows.append(rows)
        summaries.append(summarize(name, unit, rows))
        s = summaries[-1][0]
        print(f"  {s['n']} trials: {a} = {s['mean_A']:.1f}, {b} = {s['mean_B']:.1f} {unit}; "
              f"{b} − {a} = {s['mean_difference']:+.1f} [{s['ci_low']:.1f}, {s['ci_high']:.1f}]")

    write_csv(cue_dir / "trials.csv", [r for rows in all_rows for r in rows])
    write_csv(cue_dir / "summary.csv", [s for summary in summaries for s in summary])
    plot(all_rows, summaries, cue_dir / "cues.png",
         f"Acoustic cues per substitution — {settings.name} (voice {settings.voice})")
    print(f"Done. See {cue_dir}")


if __name__ == "__main__":
    main()
