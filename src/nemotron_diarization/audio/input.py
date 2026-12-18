from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import TypeAlias

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
AudioArray: TypeAlias = NDArray[np.floating] | NDArray[np.int16]


@dataclass(frozen=True)
class PCM:
    samples: AudioArray
    sample_rate: int = SAMPLE_RATE


AudioInput: TypeAlias = str | Path | PCM | AudioArray


def read_audio(audio: AudioInput, *, sample_rate: int | None = None) -> NDArray[np.float32]:
    if isinstance(audio, PCM):
        wave, rate = np.asarray(audio.samples), audio.sample_rate
    elif isinstance(audio, np.ndarray):
        if sample_rate is None:
            raise ValueError("sample_rate is required for a NumPy array")
        wave, rate = audio, sample_rate
    else:
        wave, rate = sf.read(audio, dtype="float32")
    if not isinstance(rate, (int, np.integer)) or isinstance(rate, bool) or rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if wave.ndim not in (1, 2) or (wave.ndim == 2 and wave.shape[1] == 0):
        raise ValueError("Expected PCM shaped [samples] or [samples, channels]")
    if wave.dtype == np.int16:
        wave = wave.astype(np.float32) * np.float32(1 / 32768)
    elif np.issubdtype(wave.dtype, np.floating):
        wave = wave.astype(np.float32, copy=False)
    else:
        raise ValueError("PCM samples must be floating point or int16")
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if not np.isfinite(wave).all():
        raise ValueError("PCM contains non-finite samples")
    if rate != SAMPLE_RATE and wave.size:
        divisor = gcd(rate, SAMPLE_RATE)
        wave = resample_poly(wave, SAMPLE_RATE // divisor, rate // divisor)
    return np.ascontiguousarray(wave)
