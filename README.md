# Nemotron 3 Diarization TensorRT

Run [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) locally on an NVIDIA GPU. The model identifies when up to eight speakers are active, including overlapping speech.

## Installation

Requires Linux x86-64, Python 3.11–3.13, and an NVIDIA driver compatible with CUDA 12.9. Install from the repository root.

```bash
python -m pip install 'torch==2.11.0+cu129' --extra-index-url https://download.pytorch.org/whl/cu129
python -m pip install .
```

On first use, the library downloads the model from Hugging Face and builds a TensorRT engine for your GPU. Set `NEMOTRON_TRT_CACHE` to change the engine cache directory.

## Usage

```python
from nemotron_diarization import Diarizer

diarizer = Diarizer.from_pretrained()

for segment in diarizer.diarize("meeting.wav"):
    print(segment.speaker, segment.start, segment.end)

results = diarizer.diarize_batch(["meeting-a.wav", "meeting-b.wav"])
```

Segment times are in seconds. Batch results follow the input order. Pass `PCM(samples, sample_rate)` in place of a file path to use an in-memory floating-point waveform.

## Streaming

```python
def diarize_stream(diarizer, pcm_blocks):
    stream = diarizer.stream("ultra_low_latency")
    for block in pcm_blocks:
        yield stream.push(block)
    yield stream.finish()
```

Pass mono 16 kHz floating-point PCM in blocks of any size. Each result contains `start_frame` and an array of speaker probabilities with shape `(frames, 8)` at 10 ms resolution. The available input buffers are 0.32 s (`ultra_low_latency`), 0.64 s (`very_low_latency`), and 1.04 s (`low_latency`, the default).

## NVFP4

FP16 is the default. Select NVFP4 on NVIDIA Blackwell GPUs.

```python
diarizer = Diarizer.from_pretrained(precision="nvfp4")
```

## Benchmarks

Measured on an RTX 5080. Offline throughput uses batch size 8. Streaming latency measures processing after a 1.04 s input buffer is ready. DER uses three full AMI SDM test recordings with overlapping speech included.

| Backend | Audio seconds per second | Streaming p95 | DER |
| --- | ---: | ---: | ---: |
| Transformers CUDA FP32 | 1,151 | 12.88 ms | 27.90% |
| TensorRT FP16 | 13,909 | 3.17 ms | 27.93% |
| TensorRT NVFP4 | 18,503 | 3.12 ms | 28.28% |

See [examples](examples/), [benchmark tooling](benchmarks/), and [raw results](benchmarks/rtx5080.csv).

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for code licenses and attribution. The model weights are available under the [NVIDIA model terms](https://huggingface.co/nvidia/Nemotron-3-Diarization#licenseterms-of-use).
