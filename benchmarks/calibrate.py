import argparse
import json
from collections.abc import Callable
from pathlib import Path

import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

from nemotron_diarization.audio.input import read_audio
from nemotron_diarization.backend.models import MODEL_ID, Checkpoint
from nemotron_diarization.backend.network import TOWER


@torch.inference_mode()
def calibrate(checkpoint: Checkpoint, audio: list[str], device: str, duration: float) -> dict[str, float]:
    processor = AutoProcessor.from_pretrained(checkpoint.path)
    model = AutoModelForAudioFrameClassification.from_pretrained(checkpoint.path).to(device).eval()
    maxima: dict[str, torch.Tensor] = {}

    def observe(name: str) -> Callable[[torch.nn.Module, tuple[torch.Tensor, ...]], None]:
        def hook(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            value = args[0].abs().amax()
            maxima[name] = torch.maximum(maxima[name], value) if name in maxima else value

        return hook

    names = ("self_attn.q_proj", "self_attn.o_proj", "mlp.fc1", "mlp.fc2")
    for index, layer in enumerate(model.model.audio_tower.layers):
        for name in names:
            layer.get_submodule(name).register_forward_pre_hook(observe(TOWER + f"layers.{index}." + name))
    for path in audio:
        wave = read_audio(path)[: round(duration * 16000)]
        inputs = processor(wave, sampling_rate=16000, return_tensors="pt").to(device)
        model(**inputs)
    return {name: float(value) for name, value in maxima.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = Checkpoint.load(args.model, None)
    values = calibrate(checkpoint, args.audio, args.device, args.seconds)
    args.output.write_text(
        json.dumps(
            {
                "format": 1,
                "checkpoint_sha256": checkpoint.digest,
                "activation_maxima": values,
                "source_audio": sorted({Path(path).stem for path in args.audio}),
                "seconds_per_file": args.seconds,
            },
            sort_keys=True,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
