import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from nemotron_diarization import PCM, Diarizer
from nemotron_diarization.audio.input import read_audio
from nemotron_diarization.backend.features import AudioFeatures
from nemotron_diarization.backend.models import Checkpoint
from nemotron_diarization.backend.nvfp4 import pack_weights

pytestmark = [pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")]


@pytest.fixture(scope="module")
def checkpoint_dir() -> Path:
    if path := os.environ.get("NEMOTRON_TEST_MODEL"):
        return Path(path)
    pytest.skip("set NEMOTRON_TEST_MODEL to a local Hugging Face checkpoint directory")


@pytest.fixture(scope="module")
def diarizer(checkpoint_dir: Path) -> Diarizer:
    return Diarizer.from_pretrained(checkpoint_dir, cache_dir=os.environ.get("NEMOTRON_TRT_CACHE"))


def wave() -> np.ndarray:
    if path := os.environ.get("NEMOTRON_TEST_AUDIO"):
        return read_audio(path)[: 72 * 16000]
    t = np.arange(17 * 16000 + 19, dtype=np.float32) / 16000
    return (0.15 * np.sin(2 * np.pi * 170 * t) * (np.sin(t * 2) > 0)).astype(np.float32)


def test_nvfp4_packing() -> None:
    tensor = torch.tensor([[0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]], device="cuda")
    packed, scales, global_scale = pack_weights(tensor)
    np.testing.assert_array_equal(packed, [[0x10, 0x32, 0x54, 0x76, 0x90, 0xBA, 0xDC, 0xFE]])
    assert scales.shape == (1, 1)
    assert global_scale[0] > 0


def test_features_match_transformers(checkpoint_dir: Path) -> None:
    transformers = pytest.importorskip("transformers")
    hf = transformers.AutoProcessor.from_pretrained(checkpoint_dir)
    model = Checkpoint.load(checkpoint_dir, None)
    features = AudioFeatures(model.processor["feature_extractor"], torch.device("cuda:0"))
    audio = np.random.default_rng(123).standard_normal(11201).astype(np.float32)
    count = len(audio) // 160
    ref = hf(audio, sampling_rate=16000, return_tensors="pt").input_features[0, :count]
    calculated = features.extract(audio, 0, count).cpu()
    torch.testing.assert_close(calculated.float(), ref, atol=0.004, rtol=0.001)
    start = 12
    origin = start * 160 - 201
    shifted = features.extract(audio[origin:], start, count - start, origin).cpu()
    torch.testing.assert_close(shifted, calculated[start:], atol=0, rtol=0)


def test_transformers_offline_parity(checkpoint_dir: Path, diarizer: Diarizer) -> None:
    transformers = pytest.importorskip("transformers")
    audio = wave()
    processor = transformers.AutoProcessor.from_pretrained(checkpoint_dir)
    model = transformers.AutoModelForAudioFrameClassification.from_pretrained(checkpoint_dir).cuda().eval()
    with torch.inference_mode():
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to("cuda")
        ref = model(**inputs).logits[0, : len(audio) // 160].sigmoid().cpu().numpy()
    result = diarizer.predict_frames_batch([PCM(audio)])[0].probabilities
    assert np.abs(ref - result).mean() <= 0.01
    assert np.mean((ref > 0.5) == (result > 0.5)) >= 0.99


def test_batch_length_and_order(diarizer: Diarizer) -> None:
    audio = wave()[: 6 * 16000]
    inputs = [PCM(audio), PCM(audio[: 160 * 8 + 19]), PCM(audio[:3900]), PCM(np.empty(0, dtype=np.float32))]
    result = diarizer.predict_frames_batch(inputs)
    assert [len(item.probabilities) for item in result] == [600, 8, 24, 0]
    for item, frames in zip(inputs, result, strict=True):
        separate = diarizer.predict_frames_batch([item])[0]
        np.testing.assert_allclose(frames.probabilities, separate.probabilities, atol=0.007, rtol=0)


def test_array_and_file_diarization_match(diarizer: Diarizer, tmp_path: Path) -> None:
    audio = wave()[: 3 * 16000]
    path = tmp_path / "speech.wav"
    sf.write(path, audio, 16000, subtype="FLOAT")
    frames = diarizer.predict_frames_batch([path, audio], sample_rate=16000)
    np.testing.assert_allclose(frames[0].probabilities, frames[1].probabilities, atol=0.007, rtol=0)
    expected = diarizer.diarize(path)
    assert diarizer.diarize(audio, sample_rate=16000) == expected
    assert diarizer.diarize_batch([path, audio], sample_rate=16000) == [expected, expected]


def test_stream_push_partitions_and_flush(diarizer: Diarizer) -> None:
    audio = wave()[: 33 * 16000 + 19]

    def stream(partitions: list[np.ndarray]) -> np.ndarray:
        session = diarizer.stream("ultra_low_latency")
        cursor = 0
        outputs = []
        for part in partitions:
            result = session.push(part)
            assert result.start_frame == cursor
            outputs.append(result.probabilities)
            cursor += len(result.probabilities)
        tail = session.finish()
        assert tail.start_frame == cursor
        with pytest.raises(RuntimeError, match="already finished"):
            session.finish()
        return np.concatenate([*outputs, tail.probabilities])

    whole = stream([audio])
    partitioned = stream(list(np.array_split(audio, 181)))
    assert len(whole) == len(audio) // 160
    np.testing.assert_array_equal(whole, partitioned)


def test_transformers_streaming_parity(checkpoint_dir: Path, diarizer: Diarizer) -> None:
    transformers = pytest.importorskip("transformers")
    audio = wave()[: 48 * 16000 + 19]
    processor = transformers.AutoProcessor.from_pretrained(checkpoint_dir)
    model = transformers.AutoModelForAudioFrameClassification.from_pretrained(checkpoint_dir).cuda().eval()
    frames = len(audio) // 160
    committed, lookahead = 72, 32
    chunks = []
    with torch.inference_mode():
        features = processor(audio, sampling_rate=16000, return_tensors="pt").input_features[:, :frames].cuda()
        position, cache = 0, None
        while position + committed + lookahead <= frames:
            out = model(
                input_features=features[:, position : position + committed + lookahead],
                speaker_cache=cache,
                num_lookahead_frames=lookahead // 8,
            )
            chunks.append(out.logits)
            cache = out.speaker_cache
            position += committed
        if position < frames:
            chunks.append(
                model(
                    input_features=features[:, position:],
                    speaker_cache=cache,
                    num_lookahead_frames=0,
                ).logits
            )
        reference = torch.cat(chunks, dim=1).sigmoid()[0].cpu().numpy()
    stream = diarizer.stream()
    current = np.concatenate((stream.push(audio).probabilities, stream.finish().probabilities))
    assert len(current) == frames
    assert np.abs(reference - current).mean() <= 0.01
    assert np.mean((reference > 0.5) == (current > 0.5)) >= 0.99


def test_nvfp4_inference(checkpoint_dir: Path, diarizer: Diarizer) -> None:
    if torch.cuda.get_device_capability() < (10, 0):
        pytest.skip("requires NVFP4 Tensor Cores")
    quantized = Diarizer.from_pretrained(checkpoint_dir, precision="nvfp4")
    audio = PCM(wave()[: 3 * 16000])
    fp16 = diarizer.predict_frames_batch([audio])[0].probabilities
    nvfp4 = quantized.predict_frames_batch([audio])[0].probabilities
    assert nvfp4.shape == fp16.shape
    assert np.isfinite(nvfp4).all()
    assert np.abs(nvfp4 - fp16).mean() <= 0.05
