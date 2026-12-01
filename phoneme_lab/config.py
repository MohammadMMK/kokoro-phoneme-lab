"""Read the experiment settings from a TOML file (see data/example.toml)."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from . import ITALIAN_VOICES


@dataclass
class Variant:
    """One version of the audio: the original, or one phoneme swapped for another."""

    label: str                 # shown in the HTML, e.g. "p → β"
    source: str | None = None  # phoneme to replace (None for the original)
    target: str | None = None  # what to put instead
    extra: dict[str, str] | None = None  # replaced together with source, e.g. {"S": "θθ"}


@dataclass
class Settings:
    name: str             # used as the output folder name
    voice: str
    text: str
    speed: float
    seed: int
    min_tokens: int
    max_tokens: int
    variants: list[Variant]  # variants[0] is always the unchanged original


def load_settings(path: str | Path) -> Settings:
    path = Path(path)
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    voice = raw.get("voice", "if_sara")
    if voice not in ITALIAN_VOICES:
        raise ValueError(f"voice must be one of {ITALIAN_VOICES}, got {voice!r}")

    text = raw.get("text", "").strip()
    if not text:
        raise ValueError("The settings file has no `text`.")

    # Every item in every `to` list becomes its own variant.
    variants = [Variant(label="original")]
    for rule in raw.get("substitutions", []):
        source = rule["from"]
        # Kokoro writes a long s as one symbol, "S". With double_long_s = true,
        # each S becomes the replacement written twice (S -> θθ when s -> θ).
        double = rule.get("double_long_s", False)
        if double and source != "s":
            raise ValueError(f'double_long_s only works with from = "s", not {source!r}')
        for target in rule["to"]:
            extra = {"S": target * 2} if double else None
            label = f"{source} → {target}" + (f" (S → {target * 2})" if double else "")
            variants.append(Variant(label=label, source=source, target=target, extra=extra))

    return Settings(
        name=raw.get("name", path.stem),
        voice=voice,
        text=text,
        speed=float(raw.get("speed", 1.0)),
        seed=int(raw.get("seed", 0)),
        min_tokens=int(raw.get("min_tokens", 100)),
        max_tokens=int(raw.get("max_tokens", 250)),
        variants=variants,
    )
