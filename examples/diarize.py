import argparse

from nemotron_diarization import Diarizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--precision", choices=("fp16", "nvfp4"), default="fp16")
    parser.add_argument("--model", default="nvidia/Nemotron-3-Diarization")
    args = parser.parse_args()
    model = Diarizer.from_pretrained(args.model, precision=args.precision)
    for path, segments in zip(args.audio, model.diarize_batch(args.audio), strict=True):
        for segment in segments:
            print(f"{path}\t{segment.start:.2f}\t{segment.end:.2f}\tspeaker_{segment.speaker}")


if __name__ == "__main__":
    main()
