import argparse
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import hf_hub_download

AMI_REVISION = "8cdaae2eaf968f3b000b6eb1204ab9b8db006ed0"


def extract_test(output: Path) -> Path:
    for shard in range(3):
        extract("test", shard, output, limit=16)
    return output


def extract(split: str, shard: int, output: Path, limit: int) -> list[str]:
    filename = f"sdm/{split}-{shard:05}-of-00003.parquet"
    source = hf_hub_download("diarizers-community/ami", filename, repo_type="dataset", revision=AMI_REVISION)
    return unpack(Path(source), output, limit)


def unpack(source: Path, output: Path, limit: int) -> list[str]:
    output.mkdir(parents=True, exist_ok=True)
    table = pq.ParquetFile(source)
    paths = []
    for batch in table.iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        audio = row["audio"]
        name = row.get("meeting_id") or Path(audio["path"]).stem.split(".")[0]
        path = output / f"{name}.wav"
        wave, rate = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
        sf.write(path, wave, rate, subtype="FLOAT")
        paths.append(str(path))
        if len(paths) == limit:
            break
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3)
    parser.add_argument("--parquet", type=Path)
    args = parser.parse_args()
    paths = (
        unpack(args.parquet, args.output, args.limit) if args.parquet else extract(args.split, args.shard, args.output, args.limit)
    )
    print(json.dumps(paths))


if __name__ == "__main__":
    main()
