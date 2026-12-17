import argparse
import csv
import json
from collections.abc import Callable
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from typing import Any

import numpy as np
import pynvml
import torch

from nemotron_diarization import PCM, Diarizer
from nemotron_diarization.audio.input import read_audio
from nemotron_diarization.audio.types import to_segments
from nemotron_diarization.backend.models import MODEL_ID, Checkpoint


class Reference:
    def __init__(self, path: Path, device: str) -> None:
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(path)
        self.model = AutoModelForAudioFrameClassification.from_pretrained(path).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def offline(self, waves: list[PCM]) -> list[np.ndarray]:
        inputs = self.processor([wave.samples for wave in waves], sampling_rate=16000, return_tensors="pt").to(self.device)
        values = self.model(**inputs).logits.sigmoid().cpu().numpy()
        return [row[: len(wave.samples) // 160] for row, wave in zip(values, waves, strict=True)]

    @torch.inference_mode()
    def streaming(self, wave: PCM) -> list[float]:
        processor = self.processor
        first, cache, position = True, None, 0
        durations = []
        while position < len(wave.samples):
            start = 0 if first else processor.audio_chunk_start(position // 160)
            samples = processor.num_samples_first_audio_chunk if first else processor.num_samples_per_audio_chunk
            last = start + samples >= len(wave.samples)
            audio = wave.samples[start : None if last else start + samples]
            if len(audio) < 512 and not first:
                break
            begin = perf_counter()
            inputs = processor(
                audio,
                sampling_rate=16000,
                is_streaming=True,
                is_first_audio_chunk=first,
                is_last_audio_chunk=last,
                return_tensors="pt",
            ).to(self.device)
            outputs = self.model(**inputs, speaker_cache=cache, num_lookback_frames=0)
            cache = outputs.speaker_cache
            outputs.logits.sigmoid().cpu()
            durations.append((perf_counter() - begin) * 1000)
            if last:
                break
            first = False
            position += processor.num_mel_frames_per_step * 160
        return durations


class Memory:
    def __init__(self, handle: Any) -> None:
        self.handle = handle
        self.stop = Event()
        self.initial = int(pynvml.nvmlDeviceGetMemoryInfo(handle).used)
        self.peak = self.initial
        self.thread = Thread(target=self.sample, daemon=True)

    def sample(self) -> None:
        while not self.stop.wait(0.01):
            self.peak = max(self.peak, int(pynvml.nvmlDeviceGetMemoryInfo(self.handle).used))

    def __enter__(self) -> "Memory":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.stop.set()
        self.thread.join()


def der_metric(outputs: list[np.ndarray], audio: list[Path], rttm: Path) -> float:
    from pyannote.core import Annotation, Segment, Timeline
    from pyannote.database.util import load_rttm
    from pyannote.metrics.diarization import DiarizationErrorRate

    references = load_rttm(rttm)
    metric = DiarizationErrorRate(collar=0, skip_overlap=False)
    for values, path in zip(outputs, audio, strict=True):
        hypothesis = Annotation(uri=path.stem)
        for index, segment in enumerate(to_segments(values, 0.5)):
            hypothesis[Segment(segment.start, segment.end), index] = str(segment.speaker)
        metric(references[path.stem], hypothesis, uem=Timeline([Segment(0, len(values) / 100)]))
    return 100 * abs(metric)


def benchmark(
    backend: str,
    run: Callable[[list[PCM]], list[np.ndarray]],
    inputs: list[PCM],
    iterations: int,
    batch_sizes: list[int],
) -> list[dict[str, str | float | int]]:
    rows = []
    for batch in batch_sizes:
        waves = [inputs[i % len(inputs)] for i in range(batch)]
        seconds = sum(len(wave.samples) for wave in waves) / 16000
        for _ in range(3):
            run(waves)
        timings = []
        for _ in range(iterations):
            begin = perf_counter()
            run(waves)
            timings.append(perf_counter() - begin)
        rows.append(
            {
                "backend": backend,
                "batch": batch,
                "audio_s_per_s": round(seconds / float(np.median(timings)), 2),
                "offline_p50_ms": round(float(np.median(timings)) * 1000, 2),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+", type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--backend", choices=("reference", "fp16", "nvfp4"), required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--rttm", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--seconds", type=float, default=90)
    parser.add_argument("--der-seconds", type=float, default=0, help="zero scores full recordings")
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8])
    parser.add_argument("--offline-only", action="store_true", help="skip the streaming benchmark")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.batch_sizes) < 1 or args.iterations < 1 or args.seconds < 0.01:
        parser.error("batch sizes and iterations must be positive, and --seconds must be at least 0.01")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    torch.cuda.init()
    torch.cuda.synchronize(device)
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(str(torch.cuda.get_device_properties(device).uuid))
    recordings = [read_audio(path) for path in args.audio]
    inputs = [PCM(audio[: round(args.seconds * 16000)]) for audio in recordings]
    stream_setup_ms = 0.0
    with Memory(handle) as memory:
        begin = perf_counter()
        if args.backend == "reference":
            reference = Reference(Checkpoint.load(args.model, None).path, str(device))
            run = reference.offline
            stream_run = reference.streaming
        else:
            diarizer = Diarizer.from_pretrained(
                args.model,
                device=device,
                precision=args.backend,
                max_batch_size=max(args.batch_sizes),
                cache_dir=args.cache_dir,
                calibration=args.calibration,
            )

            def run(waves: list[PCM]) -> list[np.ndarray]:
                return [frames.probabilities for frames in diarizer.predict_frames_batch(waves)]

            def stream_run(wave: PCM) -> list[float]:
                nonlocal stream_setup_ms
                now = perf_counter()
                stream = diarizer.stream()
                torch.cuda.synchronize(device)
                stream_setup_ms = (perf_counter() - now) * 1000
                timings = []
                samples = wave.samples
                cursor = (13 * 8 - 1) * 160 + 200
                stream.push(samples[:cursor])
                while cursor + 11520 <= len(samples):
                    now = perf_counter()
                    stream.push(samples[cursor : cursor + 11520])
                    timings.append((perf_counter() - now) * 1000)
                    cursor += 11520
                stream.push(samples[cursor:])
                stream.finish()
                return timings

        setup_s = perf_counter() - begin
        rows = benchmark(args.backend, run, inputs, args.iterations, args.batch_sizes)
        stream_ms = [] if args.offline_only else stream_run(inputs[0])[3:]
        end = round(args.der_seconds * 16000) if args.der_seconds else None
        values = [run([PCM(audio[:end])])[0] for audio in recordings] if args.rttm else []
        der = der_metric(values, args.audio, args.rttm) if args.rttm else None
    for row in rows:
        row.update(
            {
                "setup_s": round(setup_s, 2),
                "peak_extra_gpu_mib": round((memory.peak - memory.initial) / 2**20),
                "stream_setup_ms": round(stream_setup_ms, 2),
                "stream_p50_ms": round(float(np.median(stream_ms)), 2) if stream_ms else "",
                "stream_p95_ms": round(float(np.percentile(stream_ms, 95)), 2) if stream_ms else "",
                "der_percent": round(der, 3) if der is not None else "",
            }
        )
    if args.csv:
        exists = args.csv.is_file()
        with args.csv.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            if not exists:
                writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
