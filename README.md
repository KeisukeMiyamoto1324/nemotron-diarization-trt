# Nemotron 3 Diarization TensorRT

Run [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) locally on an NVIDIA GPU. The model identifies when up to eight speakers are active, including overlapping speech.

## Installation

Requires Linux x86-64 (glibc 2.28 or later), CPython 3.11–3.13, Git, and an NVIDIA driver compatible with CUDA 12.9.

```bash
python -m pip install "nemotron-diarization-trt @ git+https://github.com/KeisukeMiyamoto1324/nemotron-diarization-trt.git"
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

Segment times are in seconds. Batch results follow the input order.

## Use in-memory audio

```python
segments = diarizer.diarize(waveform, sample_rate=48000)
results = diarizer.diarize_batch([waveform, "meeting.wav"], sample_rate=48000)
frames = diarizer.predict_frames_batch([waveform], sample_rate=48000)
```

Pass normalized floating-point or `int16` PCM arrays with shape `(samples,)` or `(samples, channels)`. The library averages channels and resamples to 16 kHz as needed. In a batch, `sample_rate` applies to bare arrays. Wrap arrays in `PCM(samples, sample_rate)` to specify a separate rate for each recording.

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

Measured on an RTX 5080 using all 16 AMI SDM test meetings, the 30.4 s input buffer, forced-aligned references, zero collar, and overlap included.

| Backend | DER | Real-time speedup (batch size 16) |
| --- | ---: | ---: |
| Nemotron 3 NeMo BF16 | 11.13% | 5,387× |
| Nemotron 3 Transformers FP32 | 11.35% | 806× |
| Nemotron 3 TensorRT FP16 | 11.40% | 12,774× |
| Nemotron 3 TensorRT NVFP4 | 12.75% | 17,194× |
| Streaming Sortformer v2.1 NeMo BF16 | 19.56% | 1,851× |

Speedup is the total duration of the 16 recordings (9.06 hours) divided by the median of three timed runs after two warm-ups. Timing starts with decoded PCM and ends when all speaker segments are available. Model loading and engine building happen before timing.

See the [benchmark instructions](benchmarks/README.md) to reproduce the comparison.

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for code licenses and attribution. The model weights are available under the [NVIDIA model terms](https://huggingface.co/nvidia/Nemotron-3-Diarization#licenseterms-of-use).
