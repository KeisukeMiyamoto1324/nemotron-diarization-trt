import argparse
import csv
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download

from benchmarks.ami import extract_test
from nemotron_diarization import Diarizer
from nemotron_diarization.audio.input import read_audio
from nemotron_diarization.audio.types import to_segments
from nemotron_diarization.backend.models import MODEL_ID, REVISION, Checkpoint

SORTFORMER_ID = "nvidia/diar_streaming_sortformer_4spk-v2.1"
SORTFORMER_REVISION = "cd03eee90fbec18297ac31b8c21546e596b7f71c"
BACKENDS = ("nemo-bf16", "transformers-fp32", "fp16", "nvfp4", "sortformer-bf16")


def make_manifest(audio_dir: Path, labels_dir: Path, output: Path) -> dict[str, dict[str, Any]]:
    labels = sorted(labels_dir.glob("*.rttm"))
    if len(labels) != 16:
        raise ValueError(f"Expected 16 forced-aligned AMI test RTTMs in {labels_dir}, got {len(labels)}")
    manifest = {}
    for label in labels:
        audio = audio_dir / f"{label.stem}.wav"
        info = sf.info(audio)
        if (info.samplerate, info.channels) != (16000, 1):
            raise ValueError(f"Expected 16 kHz mono AMI SDM audio: {audio}")
        manifest[label.stem] = {
            "audio_filepath": str(audio),
            "offset": 0,
            "duration": info.duration,
            "rttm_filepath": str(label),
        }
    output.write_text("".join(json.dumps(row) + "\n" for row in manifest.values()))
    return manifest


def run_nemo(
    root: Path,
    manifest: Path,
    output: Path,
    model_file: Path,
    cache_size: int,
    device: int,
) -> None:
    script = root / "examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            f"model_path={model_file}",
            f"dataset_manifest={manifest}",
            f"out_rttm_dir={output}",
            f"cuda={device}",
            "batch_size=32",
            "max_batch_dur=5000",
            "collar=0",
            "ignore_overlap=false",
            "precision=bf16",
            "compile_encoder=false",
            f"spkcache_len={cache_size}",
            "chunk_len=340",
            "chunk_right_context=40",
            "fifo_len=40",
            "spkcache_update_period=300",
            "bypass_postprocessing=true",
        ],
        check=True,
    )


def predictor(backend: str, model: str, cache_dir: Path | None, device: str) -> Callable[[str], np.ndarray]:
    if backend == "transformers-fp32":
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        checkpoint = Checkpoint.load(model, None)
        processor = AutoProcessor.from_pretrained(checkpoint.path)
        reference = AutoModelForAudioFrameClassification.from_pretrained(checkpoint.path).to(device, dtype=torch.float32).eval()

        def predict(audio: str) -> np.ndarray:
            wave = read_audio(audio)
            inputs = processor(wave, sampling_rate=16000, return_tensors="pt").to(device)
            return reference(**inputs).logits[0, : len(wave) // 160].sigmoid().cpu().numpy()

        return predict

    precision = "fp16" if backend == "fp16" else "nvfp4"
    diarizer = Diarizer.from_pretrained(model, precision=precision, cache_dir=cache_dir, device=device)
    return lambda audio: diarizer.predict_frames_batch([audio])[0].probabilities


@torch.inference_mode()
def run_local(
    backend: str, manifest: dict[str, dict[str, Any]], output: Path, model: str, cache_dir: Path | None, device: str
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    predict = predictor(backend, model, cache_dir, device)
    for meeting, row in manifest.items():
        probabilities = predict(row["audio_filepath"])
        lines = [
            f"SPEAKER {meeting} 1 {s.start:.3f} {s.end - s.start:.3f} <NA> <NA> speaker_{s.speaker} <NA> <NA>\n"
            for s in to_segments(probabilities, 0.5)
        ]
        (output / f"{meeting}.rttm").write_text("".join(lines))
        print(f"{backend} {meeting}", flush=True)


def metric_row(backend: str, meeting: str, stats: dict[str, Any], count_error: int) -> dict[str, str | int]:
    scored = stats["SCORED_SPEAKER"]
    fa, miss, conf = (100 * stats[key] / scored for key in ("FALARM_SPEAKER", "MISSED_SPEAKER", "SPEAKER_ERROR"))
    return {
        "backend": backend,
        "meeting": meeting,
        "der_percent": f"{fa + miss + conf:.6f}",
        "false_alarm_percent": f"{fa:.6f}",
        "miss_percent": f"{miss:.6f}",
        "confusion_percent": f"{conf:.6f}",
        "scored_speaker_seconds": f"{scored:.3f}",
        "speaker_count_error": count_error,
    }


def score(backend: str, manifest: dict[str, dict[str, Any]], output: Path) -> list[dict[str, str | int]]:
    from nemo.collections.asr.metrics.der import make_diar_annotation, make_uem_timeline, score_labels  # pyright: ignore[reportMissingImports]
    from nemo.collections.asr.parts.utils.speaker_utils import rttm_to_labels  # pyright: ignore[reportMissingImports]

    references, hypotheses, regions = [], [], []
    count_errors = {}
    for meeting, row in manifest.items():
        duration = row["duration"]
        ref = make_diar_annotation(rttm_to_labels(row["rttm_filepath"]), meeting)
        hyp = make_diar_annotation(rttm_to_labels(output / f"{meeting}.rttm"), meeting, audio_end=duration)
        references.append((meeting, ref))
        hypotheses.append((meeting, hyp))
        regions.append(make_uem_timeline([[0, duration]], meeting))
        count_errors[meeting] = abs(len({s.speaker for s in ref}) - len({s.speaker for s in hyp}))
    result, _, _ = score_labels(manifest, references, hypotheses, all_uem=regions, collar=0, ignore_overlap=False, verbose=False)
    rows = [
        metric_row(backend, meeting, next(iter(result._all_scores[meeting].values())), count_errors[meeting])
        for meeting in manifest
    ]
    total = metric_row(backend, "ALL", result._cum, sum(count_errors.values()))
    print(f"{backend} DER {total['der_percent']}%", flush=True)
    return [*rows, total]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the full AMI SDM test split with the NVIDIA 30.4 s preset.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--nemo-root", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--nemo-model", type=Path)
    parser.add_argument("--sortformer-model", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--backend", choices=BACKENDS, action="append")
    args = parser.parse_args()

    torch.set_num_threads(2)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    audio_dir = args.audio_dir.resolve() if args.audio_dir else extract_test(output / "audio")
    manifest_path = output / "manifest.jsonl"
    manifest = make_manifest(audio_dir, args.labels_dir.resolve(), manifest_path)

    results = []
    for backend in args.backend or BACKENDS:
        predictions = output / backend
        if backend == "nemo-bf16":
            model = args.nemo_model or Path(hf_hub_download(MODEL_ID, "Nemotron-3-Diarization.nemo", revision=REVISION))
            run_nemo(args.nemo_root, manifest_path, predictions, model.resolve(), 264, args.device)
        elif backend == "sortformer-bf16":
            model = args.sortformer_model or Path(
                hf_hub_download(SORTFORMER_ID, "diar_streaming_sortformer_4spk-v2.1.nemo", revision=SORTFORMER_REVISION)
            )
            run_nemo(args.nemo_root, manifest_path, predictions, model.resolve(), 188, args.device)
        else:
            run_local(backend, manifest, predictions, args.model, args.cache_dir, f"cuda:{args.device}")
        results.extend(score(backend, manifest, predictions))

    with (output / "ami_sdm_30_4.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
