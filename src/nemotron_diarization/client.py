from __future__ import annotations

import math
import os
from collections.abc import Sequence
from contextlib import contextmanager
from importlib.resources import files
from pathlib import Path
from threading import RLock
from typing import Iterator, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors import safe_open

from .audio.input import AudioInput, read_audio
from .audio.types import DiarizationFrames, SpeakerSegment, to_segments
from .backend.batching import length_batches
from .backend.engine import Engine, cached_plan
from .backend.features import HOP, WINDOW_HALF, AudioFeatures
from .backend.models import MODEL_ID, Checkpoint
from .backend.runtime import Runtime, Step
from .backend.state import SpeakerState

Precision = Literal["fp16", "nvfp4"]
StreamingMode = Literal["low_latency", "very_low_latency", "ultra_low_latency"]


class Diarizer:
    def __init__(
        self,
        checkpoint: Checkpoint,
        device: torch.device,
        max_batch_size: int,
        cache_dir: Path,
        calibration: Path | None,
        cuda_graphs: bool,
    ) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.max_batch_size = max_batch_size
        self._lock = RLock()
        with torch.cuda.device(device), torch.inference_mode():
            self._stream = torch.cuda.Stream(device)
            with torch.cuda.stream(self._stream):
                embed = Engine(cached_plan(checkpoint, "embed", max_batch_size, device, cache_dir, None), device, False)
                encode = Engine(
                    cached_plan(checkpoint, "encode", max_batch_size, device, cache_dir, calibration), device, cuda_graphs
                )
                theta = checkpoint.config["audio_config"]["rope_parameters"]["rope_theta"]
                self._runtime = Runtime(embed, encode, theta, device)
                self._features = AudioFeatures(checkpoint.processor["feature_extractor"], device)
                with safe_open(checkpoint.path / "model.safetensors", framework="pt", device="cpu") as weights:
                    self._silence = weights.get_tensor("silence_embeds").to(device, dtype=torch.float16)

    @classmethod
    def from_pretrained(
        cls,
        model: str | Path = MODEL_ID,
        *,
        revision: str | None = None,
        device: str | torch.device = "cuda",
        precision: Precision = "fp16",
        max_batch_size: int = 8,
        cache_dir: str | Path | None = None,
        calibration: str | Path | None = None,
        cuda_graphs: bool = True,
    ) -> Diarizer:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be positive")
        if precision not in ("fp16", "nvfp4"):
            raise ValueError(f"Unsupported precision: {precision}")
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Nemotron Diarization TensorRT requires NVIDIA CUDA")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if precision == "nvfp4" and torch.cuda.get_device_capability(device) < (10, 0):
            raise RuntimeError("NVFP4 requires a Blackwell or newer CUDA GPU")
        calibration_path = None
        if precision == "nvfp4":
            calibration_path = (
                Path(calibration) if calibration is not None else Path(str(files(__package__).joinpath("calibration.json")))
            )
            if not calibration_path.is_file():
                raise FileNotFoundError("NVFP4 requires a calibration JSON file. See benchmarks.calibrate.")
        elif calibration is not None:
            raise ValueError("calibration is only used with precision='nvfp4'")
        checkpoint = Checkpoint.load(model, revision)
        default_cache = os.environ.get("NEMOTRON_TRT_CACHE", Path.home() / ".cache" / "nemotron-diarization-trt")
        return cls(checkpoint, device, max_batch_size, Path(cache_dir or default_cache).expanduser(), calibration_path, cuda_graphs)

    @contextmanager
    def _execution(self) -> Iterator[None]:
        with self._lock, torch.inference_mode(), torch.cuda.device(self.device), torch.cuda.stream(self._stream):
            yield

    def _state(self, *, streaming: bool) -> SpeakerState:
        return SpeakerState(self.checkpoint.config, self._silence, streaming=streaming)

    def diarize(self, audio: AudioInput, *, sample_rate: int | None = None, threshold: float = 0.5) -> list[SpeakerSegment]:
        return self.diarize_batch([audio], sample_rate=sample_rate, threshold=threshold)[0]

    def diarize_batch(
        self, audios: Sequence[AudioInput], *, sample_rate: int | None = None, threshold: float = 0.5
    ) -> list[list[SpeakerSegment]]:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between zero and one")
        return [
            to_segments(frames.probabilities, threshold) for frames in self.predict_frames_batch(audios, sample_rate=sample_rate)
        ]

    def predict_frames_batch(self, audios: Sequence[AudioInput], *, sample_rate: int | None = None) -> list[DiarizationFrames]:
        waves = [read_audio(audio, sample_rate=sample_rate) for audio in audios]
        output = [DiarizationFrames(0, np.empty((0, 8), dtype=np.float32)) for _ in waves]
        config = self.checkpoint.config
        chunk, right = config["chunk_length"], config["chunk_right_context"]
        for indices in length_batches(waves, self.max_batch_size):
            with self._execution():
                valid = {index: len(waves[index]) // HOP for index in indices if len(waves[index]) >= HOP}
                features = {index: self._features.extract(waves[index], 0, size) for index, size in valid.items()}
                states = {index: self._state(streaming=False) for index in valid}
                results = {index: torch.empty((size, 8), dtype=torch.float32, device=self.device) for index, size in valid.items()}
                for start in range(0, max(valid.values(), default=0), chunk * 8):
                    active = [index for index in valid if start < valid[index]]
                    steps = []
                    for index in active:
                        length = valid[index]
                        # The centered reference STFT includes one trailing masked mel frame.
                        logical = min(length + 1, start + (chunk + right) * 8) - start
                        data = features[index][start : start + logical]
                        if len(data) < logical:
                            data = torch.nn.functional.pad(data, (0, 0, 0, logical - len(data)))
                        committed = min(chunk, (logical + 7) // 8)
                        steps.append(
                            Step(data, states[index], committed, min(length - start, logical), length <= start + chunk * 8)
                        )
                    for index, probabilities in zip(active, self._runtime.step(steps), strict=True):
                        results[index][start : start + len(probabilities)].copy_(probabilities)
                for index, values in results.items():
                    output[index] = DiarizationFrames(0, values.cpu().numpy())
        return output

    def stream(self, mode: StreamingMode = "low_latency") -> DiarizationStream:
        try:
            chunk, right = self.checkpoint.processor["streaming_modes"][mode]
        except KeyError as error:
            raise ValueError(f"Unknown streaming mode: {mode}") from error
        with self._execution():
            self._runtime.prepare_streaming()
            return DiarizationStream(self, chunk, right)


class DiarizationStream:
    def __init__(self, diarizer: Diarizer, chunk: int, right: int) -> None:
        self._diarizer = diarizer
        self._state = diarizer._state(streaming=True)
        self._chunk = chunk
        self._window = (chunk + right) * 8
        self._wave = np.empty(0, dtype=np.float32)
        self._origin = 0
        self._frame = 0
        self._closed = False

    def push(self, pcm: NDArray[np.floating]) -> DiarizationFrames:
        wave = np.asarray(pcm)
        if wave.ndim != 1 or not np.issubdtype(wave.dtype, np.floating) or not np.isfinite(wave).all():
            raise ValueError("Expected finite mono floating-point PCM at 16000 Hz")
        return self._consume(wave.astype(np.float32, copy=False), final=False)

    def finish(self) -> DiarizationFrames:
        return self._consume(np.empty(0, dtype=np.float32), final=True)

    def _consume(self, pcm: NDArray[np.float32], *, final: bool) -> DiarizationFrames:
        diarizer = self._diarizer
        with diarizer._execution():
            if self._closed:
                raise RuntimeError("This diarization stream has already finished")
            self._wave = np.concatenate((self._wave, pcm))
            end = self._origin + len(self._wave)
            start = self._frame
            outputs = []
            while end >= (self._frame + self._window - 1) * HOP + WINDOW_HALF:
                outputs.append(self._step(self._window, self._chunk, final=False))
            if final and (remaining := end // HOP - self._frame) > 0:
                outputs.append(self._step(remaining, (remaining + 7) // 8, final=True))
            retain_from = max(0, self._frame * HOP - WINDOW_HALF - 1)
            if final:
                self._wave = np.empty(0, dtype=np.float32)
                self._closed = True
            else:
                self._wave = self._wave[retain_from - self._origin :].copy()
                self._origin = retain_from
            values = torch.cat(outputs).cpu().numpy() if outputs else np.empty((0, 8), dtype=np.float32)
            return DiarizationFrames(start, values)

    def _step(self, count: int, commit: int, *, final: bool) -> torch.Tensor:
        diarizer = self._diarizer
        lo = max(self._origin, self._frame * HOP - WINDOW_HALF - 1)
        hi = (self._frame + count - 1) * HOP + WINDOW_HALF
        features = diarizer._features.extract(self._wave[lo - self._origin : hi - self._origin], self._frame, count, lo)
        (output,) = diarizer._runtime.step([Step(features, self._state, commit, count, final)], online=True)
        self._frame += len(output)
        return output
