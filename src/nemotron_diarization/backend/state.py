# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted for CUDA inference with TensorRT.

import math

import torch
from torch import Tensor

from .kernels import pool_scores


class SpeakerState:
    def __init__(self, config: dict, silence: Tensor, *, streaming: bool) -> None:
        settings = config["streaming_config"]
        self.capacity = settings["speaker_cache_length"]
        self.fifo_capacity = settings["fifo_length"] if streaming else config["fifo_length"]
        self.period = settings["speaker_cache_update_period"] if streaming else config["speaker_cache_update_period"]
        self.silence = silence.reshape(1, -1)
        self.silence_frames = settings["speaker_cache_silence_frames_per_speaker"]
        self.score_threshold = settings["prediction_score_threshold"]
        self.latest_boost = settings["latest_frames_score_boost"]
        budget = self.capacity // settings["num_speakers"] - self.silence_frames
        self.min_positive = int(budget * settings["min_positive_scores_rate"])
        self.strong = int(budget * settings["strong_boost_rate"])
        self.weak = int(budget * settings["weak_boost_rate"])
        self.cache = silence.new_empty((0, silence.numel()))
        self.fifo = silence.new_empty((0, silence.numel()))
        self.probs = torch.empty((0, 8), dtype=torch.float32, device=silence.device)
        self.compressed = False

    @property
    def prefix(self) -> int:
        return len(self.cache) + len(self.fifo)

    def update(self, chunk: Tensor, logits: Tensor, valid: int) -> None:
        cache_count = len(self.cache)
        fifo = torch.cat((self.fifo, chunk), dim=0)
        if len(fifo) <= self.fifo_capacity:
            self.fifo = fifo
            return
        popped = min(max(self.period, len(fifo) - self.fifo_capacity), len(fifo))
        probs = pool_scores(logits[: (self.prefix + len(chunk)) * 8], self.prefix + valid)
        cache_probs = self.probs if self.compressed else probs[:cache_count]
        self.cache = torch.cat((self.cache, fifo[:popped]), dim=0)
        self.probs = torch.cat((cache_probs, probs[cache_count : cache_count + popped]), dim=0)
        self.fifo = fifo[popped:]
        if len(self.cache) > self.capacity:
            self.compress()

    def compress(self) -> None:
        probs = self.probs
        complements = (1 - probs).clamp_min(self.score_threshold).log()
        scores = probs.clamp_min(self.score_threshold).log() - complements + complements.sum(-1, keepdim=True) - math.log(0.5)
        speech = probs > 0.5
        positive = (scores > 0) & speech
        suppress = ~speech | (~positive & (positive.sum(0, keepdim=True) >= self.min_positive))
        scores.masked_fill_(suppress, -torch.inf)
        scores[self.capacity :] += self.latest_boost
        for count, boost in ((self.strong, -2 * math.log(0.5)), (self.weak, -math.log(0.5))):
            indices = scores.topk(count, dim=0, sorted=False).indices
            scores.scatter_add_(0, indices, scores.new_full(indices.shape, boost))
        scores = torch.nn.functional.pad(scores, (0, 0, 0, self.silence_frames), value=torch.inf)
        length = len(scores)
        best = scores.T.reshape(-1).topk(self.capacity, sorted=False)
        indices = best.indices.masked_fill(best.values == -torch.inf, length * probs.shape[-1]).sort().values
        indices = torch.where(indices == length * probs.shape[-1], len(probs), (indices % length).clamp_max(len(probs)))
        self.cache = torch.cat((self.cache, self.silence), dim=0).index_select(0, indices)
        self.probs = torch.nn.functional.pad(probs, (0, 0, 0, 1)).index_select(0, indices)
        self.compressed = True
