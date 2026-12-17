# Nemotron 3 Diarization TensorRT

Run [NVIDIA Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) on a CUDA GPU. The model reports when each of up to eight speakers is active, including overlapping speech. Speaker IDs are local to each recording or streaming session.

## Installation

Python 3.11–3.13, Linux x86-64 and an NVIDIA driver compatible with CUDA 12.9 are required. NVFP4 requires a Blackwell GPU. The setup script installs the CUDA 12.9 PyTorch wheel and TensorRT 11.5.

```bash
./setup.sh
source venv/bin/activate
```

In an existing environment with a CUDA-enabled PyTorch 2.11 installation, run `pip install .`. The first load downloads the pinned Hugging Face checkpoint and builds device-specific TensorRT plans. Set `HF_TOKEN` for authenticated downloads, or pass a local Hugging Face checkpoint directory to `from_pretrained`. Set `NEMOTRON_TRT_CACHE` or pass `cache_dir` to choose where the plans and tactic caches are stored.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for code licenses and attribution. The downloaded checkpoint is covered by the [NVIDIA model terms](https://huggingface.co/nvidia/Nemotron-3-Diarization#licenseterms-of-use).

## Offline and batch inference

```python
from nemotron_diarization import Diarizer, PCM

diarizer = Diarizer.from_pretrained(device="cuda:0", precision="fp16")
for segment in diarizer.diarize("meeting.wav"):
    print(segment.speaker, segment.start, segment.end)

# Results follow the input order. PCM accepts floating-point mono or samples × channels.
results = diarizer.diarize_batch(["meeting.wav", PCM(waveform, sample_rate=48000)])
frames = diarizer.predict_frames_batch(["meeting.wav"])[0]
```

Times are in seconds. Frame probabilities have shape `(frames, 8)` at 10 ms resolution. File formats depend on libsndfile. Offline input is converted to mono 16 kHz. Use `threshold` on `diarize` or `diarize_batch` to change the default 0.5 activity threshold. Audio shorter than one 10 ms frame has an empty result.

## Streaming

```python
stream = diarizer.stream("ultra_low_latency")
for block in microphone_blocks:
    frames = stream.push(block)  # 1-D float PCM at 16 kHz, in any block size
    consume(frames.start_frame, frames.probabilities)
tail = stream.finish()
consume(tail.start_frame, tail.probabilities)
```

The `low_latency`, `very_low_latency`, and `ultra_low_latency` presets use the model's 1.04 s, 0.64 s, and 0.32 s input buffers, respectively. A push may return zero frames. `finish()` returns pending frames and closes the session. Each stream maintains its own speaker cache on the GPU. The first stream prepares two CUDA Graphs for common cache lengths. Pass `cuda_graphs=False` to trade steady-state acceleration for lower setup time.

## NVFP4

```python
diarizer = Diarizer.from_pretrained(precision="nvfp4")
```

TensorRT uses NVFP4 for the encoder projections and retains FP16 for attention, normalization, and the speaker head. The wheel includes calibration for the pinned model revision. The bundled scales were measured on the opening 180 seconds of three AMI SDM validation meetings. For another checkpoint revision or your own calibration set:

```bash
pip install '.[benchmark]'
python -m benchmarks.calibrate --output calibration.json validation/*.wav
```

Pass `calibration="calibration.json"` to `from_pretrained`. Calibration files are tied to the model digest. Their audio is used to measure activation ranges and is processed locally.

## RTX 5080 results

| Backend | Batch 1 audio s/s | Batch 4 audio s/s | Batch 8 audio s/s | Streaming step p50 / p95 | DER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Transformers CUDA FP32 | 925 | 1,197 | 1,151 | 12.46 / 12.88 ms | 27.90% |
| TensorRT FP16 | 7,007 | 12,392 | 13,909 | 3.09 / 3.17 ms | 27.93% |
| TensorRT NVFP4 | 9,615 | 15,411 | 18,503 | 2.26 / 3.12 ms | 28.28% |

Throughput and streaming latency use the opening 90 seconds of held-out AMI SDM recordings. DER uses the full EN2002b, ES2004c, and TS3003a meetings. The measured streaming times use the 1.04 s input buffer and exclude session setup. In this run, first-load setup with a cold plan cache took 20.0 s for FP16 and 26.5 s for NVFP4, with the feature projection shared. The first streaming session took 214 ms and 162 ms to prepare the graphs, respectively. See [raw results](benchmarks/rtx5080.csv).

## Reproducing the benchmarks

```bash
pip install '.[benchmark]'
python -m benchmarks.ami --split test --shard 0 --limit 3 --output evaluation
curl -fLo test.rttm https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/main/only_words/rttms/test.rttm
for backend in reference fp16 nvfp4; do
    python -m benchmarks.run evaluation/*.wav --backend "$backend" --rttm test.rttm --csv results.csv
done
```

The benchmark measures end-to-end inference on decoded PCM, including feature extraction, and excludes audio file decoding. It reports offline throughput for batch sizes 1, 4 and 8, median and p95 streaming step time, peak additional GPU memory from NVML, and DER at zero collar with overlap included.

## Tests

```bash
pip install '.[dev,benchmark]'
NEMOTRON_TEST_MODEL=/path/to/checkpoint NEMOTRON_TEST_AUDIO=/path/to/recording.wav pytest
```
