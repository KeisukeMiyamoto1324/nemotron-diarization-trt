from dataclasses import dataclass

import torch
from torch import Tensor

from .engine import Engine
from .kernels import pack_step
from .network import HIDDEN, MAX_FRAMES, MELS_PER_EMBED
from .state import SpeakerState


@dataclass
class Step:
    features: Tensor
    state: SpeakerState
    commit: int
    valid: int
    final: bool

    @property
    def size(self) -> int:
        return (len(self.features) + MELS_PER_EMBED - 1) // MELS_PER_EMBED


STREAM_GRAPH_WIDTHS = (384, 544)


class Runtime:
    def __init__(self, embedder: Engine, encoder: Engine, theta: float, device: torch.device) -> None:
        self.embedder, self.encoder = embedder, encoder
        self.device = device
        powers = torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64
        positions = torch.arange(MAX_FRAMES, device=device, dtype=torch.float32)
        phases = positions[:, None] * theta ** -powers[None, :]
        self.cos = phases.cos().half()
        self.sin = phases.sin().half()
        self.rope_tables: dict[tuple[int, int], tuple[Tensor, Tensor]] = {}

    def rope(self, count: int, width: int) -> tuple[Tensor, Tensor]:
        shape = (count, width)
        if shape not in self.rope_tables:
            self.rope_tables[shape] = (
                self.cos[:width][None].expand(count, -1, -1).contiguous(),
                self.sin[:width][None].expand(count, -1, -1).contiguous(),
            )
        return self.rope_tables[shape]

    def prepare_streaming(self) -> None:
        if not self.encoder.graph_slots or self.encoder.persistent_graphs:
            return
        for width in STREAM_GRAPH_WIDTHS:
            cos, sin = self.rope(1, width)
            self.encoder.capture(
                {
                    "embeddings": torch.zeros((1, width, HIDDEN), dtype=torch.float16, device=self.device),
                    "attention_lengths": torch.full((1,), width, dtype=torch.int32, device=self.device),
                    "conv_mask": torch.ones((1, width, 1), dtype=torch.float16, device=self.device),
                    "cos": cos,
                    "sin": sin,
                },
                persistent=True,
            )

    def step(self, steps: list[Step], *, online: bool = False) -> list[Tensor]:
        count = len(steps)
        feature_width = max(step.size for step in steps)
        features = torch.zeros((count, feature_width * MELS_PER_EMBED, 128), dtype=torch.float16, device=self.device)
        for row, step in zip(features, steps, strict=True):
            row[: len(step.features)].copy_(step.features)
        chunks = self.embedder.run({"features": features.view(count, feature_width, -1)})

        required = max(step.state.prefix + step.size for step in steps)
        multiple = 8 if required <= 64 else 32
        width = (required + multiple - 1) // multiple * multiple
        if online and self.encoder.persistent_graphs and 288 <= required <= STREAM_GRAPH_WIDTHS[-1]:
            width = next(size for size in STREAM_GRAPH_WIDTHS if size >= required)
        packed = torch.empty((count, width, HIDDEN), dtype=torch.float16, device=self.device)
        conv_mask = torch.empty((count, width, 1), dtype=torch.float16, device=self.device)
        lengths = torch.empty(count, dtype=torch.int32, device=self.device)
        for index, step in enumerate(steps):
            state = step.state
            pack_step(
                state.cache,
                state.fifo,
                chunks[index, : step.size],
                packed[index],
                conv_mask[index],
                lengths[index : index + 1],
                (step.valid + 7) // 8,
            )
        cos, sin = self.rope(count, width)
        logits = self.encoder.run(
            {"embeddings": packed, "attention_lengths": lengths, "conv_mask": conv_mask, "cos": cos, "sin": sin},
            online=online,
        )
        outputs = []
        for index, step in enumerate(steps):
            state = step.state
            start = state.prefix * 8
            count = min(step.commit * 8, step.valid)
            outputs.append(logits[index, start : start + count].float().sigmoid())
            if not step.final:
                state.update(chunks[index, : step.commit], logits[index], min(step.commit, (step.valid + 7) // 8))
        return outputs
