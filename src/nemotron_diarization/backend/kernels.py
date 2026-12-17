from typing import Any, cast

import torch
import triton
import triton.language as tl


@triton.jit
def _window(
    wave,
    window,
    output,
    samples,
    wave_origin,
    frame_start,
    FFT: tl.constexpr,
    HOP: tl.constexpr,
    WINDOW: tl.constexpr,
    PRE: tl.constexpr,
):
    frame = tl.program_id(0)
    column = tl.arange(0, FFT)
    index = (frame_start + frame) * HOP + column - FFT // 2 - wave_origin
    inside = (column >= (FFT - WINDOW) // 2) & (column < (FFT + WINDOW) // 2)
    current = tl.load(wave + index, inside & (index >= 0) & (index < samples), other=0)
    previous = tl.load(wave + index - 1, inside & (index > 0) & (index < samples), other=0)
    hann = tl.load(window + column - (FFT - WINDOW) // 2, inside, other=0)
    tl.store(output + frame * FFT + column, (current - previous * PRE) * hann)


def analysis_windows(
    wave: torch.Tensor,
    window: torch.Tensor,
    frame_start: int,
    frames: int,
    wave_origin: int,
    preemphasis: float,
) -> torch.Tensor:
    output = torch.empty((frames, 512), device=wave.device, dtype=torch.float32)
    cast(Any, _window)[(frames,)](
        wave, window, output, wave.numel(), wave_origin, frame_start, 512, 160, 400, preemphasis, enable_fp_fusion=False
    )
    return output


@triton.jit
def _pack(
    cache,
    fifo,
    chunk,
    packed,
    mask,
    length,
    cache_len,
    fifo_len,
    chunk_len,
    valid_len,
    width,
    HIDDEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    rows = index // HIDDEN
    columns = index % HIDDEN
    after_cache = rows - cache_len
    after_fifo = after_cache - fifo_len
    cached = tl.load(cache + rows * HIDDEN + columns, rows < cache_len, other=0)
    recent = tl.load(fifo + after_cache * HIDDEN + columns, (after_cache >= 0) & (after_cache < fifo_len), other=0)
    feature = tl.load(chunk + after_fifo * HIDDEN + columns, (after_fifo >= 0) & (after_fifo < chunk_len), other=0)
    tl.store(packed + index, cached + recent + feature, rows < width)
    tl.store(mask + rows, after_fifo < chunk_len, (columns == 0) & (rows < width))
    if tl.program_id(0) == 0:
        tl.store(length, cache_len + fifo_len + valid_len)


def pack_step(
    cache: torch.Tensor,
    fifo: torch.Tensor,
    chunk: torch.Tensor,
    packed: torch.Tensor,
    mask: torch.Tensor,
    length: torch.Tensor,
    valid_len: int,
) -> None:
    width = packed.shape[0]
    cast(Any, _pack)[(triton.cdiv(width * 512, 512),)](
        cache,
        fifo,
        chunk,
        packed,
        mask,
        length,
        len(cache),
        len(fifo),
        len(chunk),
        valid_len,
        width,
        512,
        512,
    )


@triton.jit
def _pool(logits, output, valid, BLOCK: tl.constexpr):
    position = tl.program_id(0)
    cells = tl.arange(0, BLOCK)
    value = tl.load(logits + position * BLOCK + cells).to(tl.float32)
    probability = 1.0 / (1.0 + tl.exp(-value))
    mean = tl.sum(tl.reshape(probability, (8, 8)), axis=0) * 0.125
    speaker = tl.arange(0, 8)
    tl.store(output + position * 8 + speaker, tl.where(position < valid, mean, 0.0))


def pool_scores(logits: torch.Tensor, valid: int) -> torch.Tensor:
    count = len(logits) // 8
    output = torch.empty((count, 8), device=logits.device, dtype=torch.float32)
    cast(Any, _pool)[(count,)](logits, output, valid, 64, num_warps=2)
    return output
