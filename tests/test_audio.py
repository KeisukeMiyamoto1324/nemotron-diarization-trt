import numpy as np
import pytest

from nemotron_diarization import PCM, SpeakerSegment
from nemotron_diarization.audio.input import read_audio
from nemotron_diarization.audio.types import to_segments


def test_downmix_and_resample() -> None:
    mono = np.sin(np.arange(2400, dtype=np.float32) * 0.1)
    wave = read_audio(PCM(np.stack((mono, -mono), axis=1), 24000))
    np.testing.assert_array_equal(wave, np.zeros(1600, dtype=np.float32))


def test_nonfinite_audio_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        read_audio(PCM(np.array([float("nan")], dtype=np.float32)))


def test_overlapping_speakers_and_final_boundary() -> None:
    scores = np.array([[0.8, 0.5], [0.9, 0.75], [0.3, 0.71], [0.7, 0.3]], dtype=np.float32)
    assert to_segments(scores, 0.5) == [
        SpeakerSegment(0, 0.00, 0.02),
        SpeakerSegment(1, 0.01, 0.03),
        SpeakerSegment(0, 0.03, 0.04),
    ]
