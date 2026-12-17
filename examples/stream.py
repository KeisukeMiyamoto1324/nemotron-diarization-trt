import argparse

import numpy as np

from nemotron_diarization import Diarizer
from nemotron_diarization.audio.input import read_audio


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio")
    parser.add_argument("--model", default="nvidia/Nemotron-3-Diarization")
    args = parser.parse_args()
    wave = read_audio(args.audio)
    model = Diarizer.from_pretrained(args.model)
    stream = model.stream("ultra_low_latency")
    for start in range(0, len(wave), 1600):
        frames = stream.push(wave[start : start + 1600])
        for offset, row in enumerate(frames.probabilities):
            active = np.flatnonzero(row > 0.5).tolist()
            if active:
                print(f"{(frames.start_frame + offset) / 100:.2f}\t{active}")
    tail = stream.finish()
    for offset, row in enumerate(tail.probabilities):
        active = np.flatnonzero(row > 0.5).tolist()
        if active:
            print(f"{(tail.start_frame + offset) / 100:.2f}\t{active}")


if __name__ == "__main__":
    main()
