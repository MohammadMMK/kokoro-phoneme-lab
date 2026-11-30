"""Acoustic measurements with Praat (through the parselmouth package).

Each function measures one cue in the interval [start, end] (seconds) of a
sound file. The interval comes from Kokoro's own phoneme durations, so it is
the time the model gave to that phoneme (in steps of 25 ms).

  centre_of_gravity  fricative place (e.g. ɸ vs f)       -> Hz
  voicing_percent    voiced vs voiceless (e.g. pᵝ vs b)   -> %
  vot                aspiration (e.g. pʰ vs p)            -> ms
"""

from functools import lru_cache

import numpy as np
import parselmouth
from parselmouth.praat import call

PITCH_FLOOR, PITCH_CEILING = 60, 400  # Hz, for finding glottal pulses
MAX_PULSE_GAP = 0.02                  # s; a longer gap between pulses = voiceless


@lru_cache(maxsize=64)
def load(path: str):
    """Load a sound and its glottal pulses (cached: each file is read once)."""
    sound = parselmouth.Sound(path)
    pulses_obj = call(sound, "To PointProcess (periodic, cc)", PITCH_FLOOR, PITCH_CEILING)
    n = call(pulses_obj, "Get number of points")
    pulses = np.array([call(pulses_obj, "Get time from index", i) for i in range(1, n + 1)])
    return sound, pulses


def voiced_intervals(pulses: np.ndarray) -> list[tuple[float, float]]:
    """Stretches where glottal pulses follow each other closely (= voicing)."""
    intervals = []
    for a, b in zip(pulses[:-1], pulses[1:]):
        if b - a <= MAX_PULSE_GAP:
            if intervals and intervals[-1][1] == a:
                intervals[-1] = (intervals[-1][0], b)
            else:
                intervals.append((a, b))
    return intervals


def centre_of_gravity(path: str, start: float, end: float) -> float:
    """Spectral centre of gravity (Hz) of the middle half of a fricative.

    A 500 Hz high-pass removes low-frequency voicing that leaks in from
    neighbouring vowels, so the value reflects the frication noise.
    """
    sound, _ = load(path)
    quarter = (end - start) / 4
    part = sound.extract_part(start + quarter, end - quarter, parselmouth.WindowShape.HAMMING, 1, False)
    part = call(part, "Filter (pass Hann band)", 500, 0, 100)  # 0 = up to the Nyquist frequency
    return call(part.to_spectrum(), "Get centre of gravity", 2)


def voicing_percent(path: str, start: float, end: float) -> float:
    """Share of the interval (0-100 %) that has regular glottal pulses."""
    _, pulses = load(path)
    voiced = sum(max(0.0, min(b, end) - max(a, start)) for a, b in voiced_intervals(pulses))
    return 100 * voiced / (end - start)


def vot(path: str, start: float, end: float) -> float:
    """Voice onset time (ms) of a stop: from the release burst to the first glottal pulse.

    1. In a window around the stop, find the longest voiceless gap (the closure + release).
    2. Voicing onset = the first glottal pulse after that gap.
    3. Burst = the sharpest rise in high-frequency energy inside the gap.
    """
    sound, pulses = load(path)
    window_start, window_end = max(start - 0.03, 0.0), min(end + 0.12, sound.xmax)

    # 1-2: the voiceless gap and the voicing onset
    inside = pulses[(pulses > window_start) & (pulses < window_end)]
    edges = np.concatenate([[window_start], inside, [window_end]])
    longest = int(np.argmax(np.diff(edges)))
    gap_start, onset = edges[longest], edges[longest + 1]

    # 3: the burst. Energy above 1 kHz in 2 ms frames, in dB; the burst is
    # where it rises most from one frame to the next.
    high = call(sound, "Filter (pass Hann band)", 1000, 0, 100)
    sr = int(sound.sampling_frequency)
    samples = high.values[0]
    frame = int(0.002 * sr)
    first, last = int((gap_start + 0.005) * sr), int(onset * sr)
    times, energy = [], []
    for i in range(first, last - frame, frame):
        times.append(i / sr)
        energy.append(10 * np.log10(np.mean(samples[i:i + frame] ** 2) + 1e-12))
    if len(energy) < 2:
        return 0.0  # no voiceless stretch found: voicing runs straight through
    burst = times[int(np.argmax(np.diff(energy))) + 1]
    return (onset - burst) * 1000
