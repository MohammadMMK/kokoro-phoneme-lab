"""Read the run settings from a TOML file (see configs/story_1_p1_half.toml)."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import ITALIAN_VOICES


@dataclass
class Settings:
    name: str                          # output folder name
    data_dir: Path                     # folder with one sub-folder per condition
    story: str                         # file name without .txt, e.g. "story_1_p1"
    fraction: float                    # part of the story to read, from the start (0.5 = first half)
    reference: str                     # unmanipulated condition, e.g. "original"
    conditions: dict[str, list[str]]   # condition -> mapping sets it may use
    mappings: dict[str, dict[str, str]]  # set name -> {source phoneme: replacement}
    allowed_clusters: list[str]        # allowed realisations of s+t and s+k
    voice: str
    speed: float
    seed: int
    min_tokens: int
    max_tokens: int
    alignment_lag_ms: float              # phoneme-time correction, see stimuli/synth.py


def load_settings(path: str | Path) -> Settings:
    path = Path(path).resolve()
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    voice = raw["voice"]
    if voice not in ITALIAN_VOICES:
        raise ValueError(f"voice must be one of {ITALIAN_VOICES}, got {voice!r}")

    mappings = {str(k): dict(v) for k, v in raw["mappings"].items()}
    conditions = {c: [str(s) for s in sets] for c, sets in raw["conditions"].items()}
    for c, sets in conditions.items():
        for s in sets:
            if s not in mappings:
                raise ValueError(f"condition {c!r} uses mapping set {s!r}, which is not defined in [mappings]")

    return Settings(
        name=raw.get("name", path.stem),
        data_dir=(path.parent / raw["data_dir"]).resolve(),  # relative to the settings file
        story=raw["story"],
        fraction=float(raw.get("fraction", 1.0)),
        reference=raw.get("reference", "original"),
        conditions=conditions,
        mappings=mappings,
        allowed_clusters=list(raw.get("allowed_clusters", [])),
        voice=voice,
        speed=float(raw.get("speed", 1.0)),
        seed=int(raw.get("seed", 0)),
        min_tokens=int(raw.get("min_tokens", 100)),
        max_tokens=int(raw.get("max_tokens", 250)),
        alignment_lag_ms=float(raw.get("alignment_lag_ms", 62.5)),
    )
