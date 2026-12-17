# AMI SDM accuracy benchmark

The benchmark runs all 16 AMI SDM test meetings with the 30.4 s input buffer and the forced-aligned labels linked by NVIDIA. It reports DER, false alarms, missed speech, speaker confusion, and speaker-count errors, using zero collar and including overlapping speech. [NVIDIA evaluation protocol](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/main/diarization_evaluation.md)

Use Python 3.12 and a CUDA 12.9 environment. The full comparison uses NVFP4 and requires a Blackwell GPU.

```bash
git clone https://github.com/NVIDIA-NeMo/Speech.git /tmp/NeMo-Speech
git -C /tmp/NeMo-Speech checkout a6ad2e07411695f6bf8fb17522b8cf55288c36cd
git clone https://github.com/nttcslab-sp/diar-forced-alignment.git /tmp/diar-labels
git -C /tmp/diar-labels checkout 9527b7c64846fb38316a610f32e9d3466bd6d8b7

python -m pip install '.[benchmark]' '/tmp/NeMo-Speech[core,common-only,asr-only]' \
    'torchaudio==2.11.0+cu129' --extra-index-url https://download.pytorch.org/whl/cu129
```

Load `HF_TOKEN` from `.env` before downloading from Hugging Face if you use authentication. From the repository root, run the benchmark.

```bash
python -m benchmarks.run \
    --nemo-root /tmp/NeMo-Speech \
    --labels-dir /tmp/diar-labels/AMI/test \
    --output /tmp/ami-sdm-benchmark
```

The command downloads the pinned AMI SDM shards and model checkpoints, then compares NeMo BF16, Transformers FP32, TensorRT FP16, TensorRT NVFP4, and Sortformer v2.1 BF16. The output directory contains the manifest, each backend's RTTM predictions, and `ami_sdm_30_4.csv` with per-meeting and aggregate results. NeMo splits feature extraction to fit 16 GB VRAM and uses batch size 32 for inference.

Use `--audio-dir` with existing 16 kHz mono WAVs named by AMI meeting ID. Use `--backend` more than once to compare a subset, for example `--backend fp16 --backend nvfp4`. Run `python -m benchmarks.run --help` for local checkpoint options.
