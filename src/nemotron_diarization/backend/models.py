import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "nvidia/Nemotron-3-Diarization"
REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
CHECKPOINT_FILES = ("config.json", "processor_config.json", "model.safetensors")


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    digest: str
    config: dict
    processor: dict

    @classmethod
    def load(cls, model: str | Path, revision: str | None) -> "Checkpoint":
        path = Path(model).expanduser()
        if not path.is_dir():
            if str(model) != MODEL_ID:
                raise FileNotFoundError(f"Expected a local {MODEL_ID} checkpoint directory: {path}")
            path = Path(snapshot_download(MODEL_ID, revision=revision or REVISION, allow_patterns=list(CHECKPOINT_FILES)))
        digest = hashlib.sha256()
        for name in CHECKPOINT_FILES:
            with (path / name).open("rb") as file:
                digest.update(hashlib.file_digest(file, "sha256").digest())
        config = json.loads((path / "config.json").read_bytes())
        processor = json.loads((path / "processor_config.json").read_bytes())
        audio, head = config["audio_config"], config["head_config"]
        architecture = (
            config["model_type"],
            audio["num_mel_bins"],
            audio["hidden_size"],
            audio["subsampling_factor"],
            audio["num_attention_heads"],
            audio["num_key_value_heads"],
            audio["hidden_act"],
            audio["rope_parameters"]["partial_rotary_factor"],
            head["num_speakers"],
            head["hidden_size"],
        )
        if architecture != ("nemotron3_diarization", 128, 512, 8, 8, 8, "gelu", 1.0, 8, 192):
            raise ValueError(f"Unsupported Nemotron 3 Diarization architecture: {architecture}")
        return cls(path, digest.hexdigest(), config, processor)
