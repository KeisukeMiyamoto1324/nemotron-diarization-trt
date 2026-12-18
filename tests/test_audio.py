from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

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


def test_array_matches_file_without_decoding(tmp_path: Path) -> None:
    samples = (np.sin(np.arange(2400) * 0.1) * 16000).astype(np.int16)
    stereo = np.stack((samples, samples // 2), axis=1)
    path = tmp_path / "speech.wav"
    sf.write(path, stereo, 24000, subtype="PCM_16")
    expected = read_audio(path)
    with patch.object(sf, "read", side_effect=AssertionError("Unexpected file decoding")):
        np.testing.assert_array_equal(read_audio(stereo, sample_rate=24000), expected)
        np.testing.assert_array_equal(read_audio(PCM(stereo, 24000)), expected)
        with pytest.raises(ValueError, match="sample_rate"):
            read_audio(stereo)


def test_overlapping_speakers_and_final_boundary() -> None:
    scores = np.array([[0.8, 0.5], [0.9, 0.75], [0.3, 0.71], [0.7, 0.3]], dtype=np.float32)
    assert to_segments(scores, 0.5) == [
        SpeakerSegment(0, 0.00, 0.02),
        SpeakerSegment(1, 0.01, 0.03),
        SpeakerSegment(0, 0.03, 0.04),
    ]
