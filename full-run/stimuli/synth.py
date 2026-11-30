"""Deterministic speech synthesis with Kokoro, straight from IPA.

Two lessons from the earlier phoneme lab are built in here.

1. Reproducibility. Kokoro's randomness sits in its iSTFTNet vocoder
   (kokoro/istftnet.py): the source signal uses a random start phase
   (torch.rand) and Gaussian noise (torch.randn). We reset the random
   generator with the seed right before EVERY chunk, so a chunk's audio does
   not depend on what was generated before it; the model runs in eval mode
   (no dropout). Same seed + settings + machine = bit-identical audio.

2. Timing ("duration mismatch"). Kokoro's predicted phoneme durations run
   about 2-2.5 frames (50-62.5 ms) BEHIND the audio: each sound starts
   earlier than the cumulative durations say. Kokoro's own timestamp code
   subtracts 3 frames for the same reason. The lag depends a little on voice
   and speed, so it is a setting (`alignment_lag_ms`); measure it for a new
   voice/speed with scripts/check_alignment.py (best shift should be ~0 ms).

A third choice keeps conditions comparable: Kokoro picks the voice style
vector by input length, so a longer condition (tʰ, kʰ) would get a slightly
different voice. We pass the length of the REFERENCE chunk for every
condition, so conditions differ only in their phonemes.
"""

import warnings
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from kokoro import KModel

from . import REPO_ID

SAMPLE_RATE = 24_000
SAMPLES_PER_FRAME = 600   # Kokoro predicts durations in frames of 600 samples (25 ms)
DEFAULT_ALIGNMENT_LAG_MS = 62.5  # earlier lab: if_sara/im_nicola at speed 0.8 and 1.0
MAX_TOKENS = 510          # Kokoro's context, including the start and end markers

warnings.filterwarnings("ignore", category=UserWarning, module="torch")
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")


def load_voice(voice: str) -> torch.Tensor:
    """The voice pack, shape [510, 1, 256]: one style vector per input length."""
    return torch.load(hf_hub_download(REPO_ID, f"voices/{voice}.pt"), weights_only=True)


def model_revision() -> str:
    """The Hugging Face commit of the model files in use (for the metadata)."""
    return Path(hf_hub_download(REPO_ID, "config.json")).parent.name


class Synthesizer:
    def __init__(self, voice: str, speed: float, seed: int, alignment_lag_ms: float = DEFAULT_ALIGNMENT_LAG_MS):
        self.model = KModel(repo_id=REPO_ID).eval()
        self.voice_pack = load_voice(voice)
        self.speed = speed
        self.seed = seed
        self.lag = round(alignment_lag_ms * SAMPLE_RATE / 1000)  # samples

    def synthesize(self, ipa: str, style_length: int):
        """IPA string -> (audio, edges).

        audio: float32 array at 24 kHz.
        edges: edges[k] = sample where token k starts, corrected for the alignment lag.
               Token 0 is a silent start marker, so IPA character j spans
               edges[j + 1] .. edges[j + 2]. edges[-1] = len(audio).
        """
        if len(ipa) + 2 > MAX_TOKENS:
            raise ValueError(f"chunk has {len(ipa)} tokens; Kokoro reads at most {MAX_TOKENS - 2}")
        unknown = {c for c in ipa if c not in self.model.vocab}
        if unknown:
            raise ValueError(f"symbols not in Kokoro's vocabulary: {sorted(unknown)}")

        torch.manual_seed(self.seed)
        style = self.voice_pack[style_length - 1]
        output = self.model(ipa, style, speed=self.speed, return_output=True)

        audio = output.audio.numpy()
        edges = np.cumsum(output.pred_dur.numpy()) * SAMPLES_PER_FRAME - self.lag
        edges = np.concatenate([[0], np.clip(edges[:-1], 0, len(audio)), [len(audio)]])
        return audio, edges
