from collections.abc import Iterator, Sequence

from numpy.typing import NDArray


def length_batches(waves: Sequence[NDArray], batch_size: int) -> Iterator[list[int]]:
    # Sorting within a bounded window lets nearby lengths share a profile and keeps input order recoverable.
    for start in range(0, len(waves), 4 * batch_size):
        indices = sorted(range(start, min(start + 4 * batch_size, len(waves))), key=lambda index: len(waves[index]))
        for offset in range(0, len(indices), batch_size):
            yield indices[offset : offset + batch_size]
