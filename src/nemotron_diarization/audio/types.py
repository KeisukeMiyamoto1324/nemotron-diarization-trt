from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class SpeakerSegment:
    speaker: int
    start: float
    end: float


@dataclass(frozen=True, slots=True)
class DiarizationFrames:
    start_frame: int
    probabilities: NDArray[np.float32]


def to_segments(probabilities: NDArray[np.float32], threshold: float) -> list[SpeakerSegment]:
    segments = []
    for speaker, active in enumerate((probabilities > threshold).T):
        boundaries = np.flatnonzero(np.diff(active, prepend=False, append=False))
        segments.extend(
            SpeakerSegment(speaker, int(start) / 100, int(end) / 100)
            for start, end in zip(boundaries[::2], boundaries[1::2], strict=True)
        )
    return sorted(segments, key=lambda segment: (segment.start, segment.speaker))
