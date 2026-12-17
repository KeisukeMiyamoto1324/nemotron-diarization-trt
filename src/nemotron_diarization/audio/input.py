from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import TypeAlias

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000


@dataclass(frozen=True)
class PCM:
    samples: NDArray[np.floating]
    sample_rate: int = SAMPLE_RATE


AudioInput: TypeAlias = str | Path | PCM


def read_audio(audio: AudioInput) -> NDArray[np.float32]:
    if isinstance(audio, PCM):
        wave, rate = np.asarray(audio.samples), audio.sample_rate
        if not np.issubdtype(wave.dtype, np.floating):
            raise ValueError("PCM samples must be floating point")
    else:
        wave, rate = sf.read(audio, dtype="float32")
    if wave.ndim not in (1, 2) or (wave.ndim == 2 and wave.shape[1] == 0) or rate <= 0:
        raise ValueError("Expected PCM shaped [samples] or [samples, channels] and a positive sample rate")
    wave = wave.astype(np.float32, copy=False)
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if not np.isfinite(wave).all():
        raise ValueError("PCM contains non-finite samples")
    if rate != SAMPLE_RATE and wave.size:
        divisor = gcd(rate, SAMPLE_RATE)
        wave = resample_poly(wave, SAMPLE_RATE // divisor, rate // divisor)
    return np.ascontiguousarray(wave)
