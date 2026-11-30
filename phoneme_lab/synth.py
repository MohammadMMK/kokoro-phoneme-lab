"""Deterministic speech synthesis with Kokoro.

Where does Kokoro's randomness come from?
  Kokoro has no diffusion step. The randomness is in the last stage, the
  iSTFTNet vocoder (kokoro/istftnet.py, SineGen / SourceModuleHnNSF): it builds
  a "source" signal from the pitch using a random starting phase (torch.rand)
  and added Gaussian noise (torch.randn). Dropout is switched off at inference.

How we make it reproducible:
  1. Reset PyTorch's random generator with a fixed seed right before EVERY
     model call, so the same input always gets the same noise, no matter what
     was generated before it.
  2. Put the model in eval mode.
  3. Use the same voice style vector for all variants of a chunk (see below).
"""

import warnings

import numpy as np
import torch
from kokoro import KModel

from . import REPO_ID

SAMPLE_RATE = 24_000
SAMPLES_PER_FRAME = 600  # Kokoro predicts durations in frames of 600 samples (25 ms)

# The audio of each phoneme starts about 2.5 frames (62.5 ms) EARLIER than its
# predicted durations say. Kokoro's own timestamps subtract 3 frames for the
# same reason. We measured 62.5 ms for both Italian voices and at speed 0.8
# and 1.0 (best split between voiced vowels and voiceless consonants);
# check it with scripts/check_alignment.py.
ALIGNMENT_LAG = 1500  # samples

# Hide harmless deprecation warnings printed by torch while loading the model.
warnings.filterwarnings("ignore", category=UserWarning, module="torch")
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")


class Synthesizer:
    def __init__(self, voice_pack: torch.Tensor, speed: float = 1.0, seed: int = 0):
        """voice_pack: the voice tensor from ItalianG2P.load_voice(), shape [510, 1, 256]."""
        self.model = KModel(repo_id=REPO_ID).eval()
        self.voice_pack = voice_pack
        self.speed = speed
        self.seed = seed

    def synthesize(self, ipa: str, style_length: int):
        """Turn an IPA string (max 510 tokens) into audio.

        style_length: Kokoro picks a slightly different voice style vector
          depending on the input length. We pass the length of the ORIGINAL
          chunk for every variant, so variants differ only in the phonemes.

        Returns (audio, edges):
          audio: float32 numpy array at 24 kHz
          edges: edges[k] = sample where token k starts. Token 0 is a silent
                 start marker, so IPA character j starts at edges[j + 1].
                 Corrected for ALIGNMENT_LAG; edges[-1] = len(audio).
        """
        torch.manual_seed(self.seed)
        style = self.voice_pack[style_length - 1]
        output = self.model(ipa, style, speed=self.speed, return_output=True)

        audio = output.audio.numpy()
        edges = np.cumsum(output.pred_dur.numpy()) * SAMPLES_PER_FRAME - ALIGNMENT_LAG
        edges = np.concatenate([[0], np.clip(edges[:-1], 0, len(audio)), [len(audio)]])
        return audio, edges
