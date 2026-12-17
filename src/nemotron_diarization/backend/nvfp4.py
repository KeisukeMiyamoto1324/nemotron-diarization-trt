# pyright: reportAttributeAccessIssue=false
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tensorrt as trt
import torch

if TYPE_CHECKING:
    from .network import Network

BLOCK = 16
FP4_MAX = 6
FP8_MAX = 448


def pack_weights(weight: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blocks = weight.float().reshape(weight.shape[0], -1, BLOCK)
    maxima = blocks.abs().amax(-1)
    global_scale = (maxima.amax().reshape(1) / (FP4_MAX * FP8_MAX)).clamp_min(2**-24).half()
    scales = (maxima / (global_scale.float() * FP4_MAX)).clamp(max=FP8_MAX).to(torch.float8_e4m3fn)
    effective = (scales.float() * global_scale.float()).half().float()
    normalized = blocks / effective.clamp_min(torch.finfo(torch.float32).tiny).unsqueeze(-1)
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], device=weight.device)
    absolute = normalized.abs().contiguous()
    codes = torch.bucketize(absolute, midpoints, out_int32=True)
    ties = (absolute == midpoints[codes.long().clamp_max(6)]) & (codes % 2 != 0)
    codes = (codes.to(torch.uint8) + ties.to(torch.uint8)) | ((normalized < 0).to(torch.uint8) << 3)
    packed = (codes[..., ::2] | (codes[..., 1::2] << 4)).reshape(weight.shape[0], -1)
    return packed.cpu().numpy(), scales.view(torch.uint8).cpu().numpy(), global_scale.cpu().numpy()


class NVFP4:
    def __init__(self, path: Path, checkpoint_digest: str, device: torch.device) -> None:
        data = json.loads(path.read_bytes())
        if data["format"] != 1 or data["checkpoint_sha256"] != checkpoint_digest:
            raise ValueError("NVFP4 calibration does not match this checkpoint")
        self.maxima: dict[str, float] = data["activation_maxima"]
        self.device = device

    @staticmethod
    def dequantize(net: trt.INetworkDefinition, value: trt.ITensor, blocks: trt.ITensor, scale: trt.ITensor) -> trt.ITensor:
        scales = net.add_dequantize(blocks, scale, trt.float16).get_output(0)
        return net.add_dequantize(value, scales, trt.float16).get_output(0)

    def project(self, graph: Network, rows: trt.ITensor, weight: np.ndarray, key: str) -> tuple[trt.ITensor, trt.ITensor]:
        maximum = float(self.maxima[key])
        if not math.isfinite(maximum) or not 0 < maximum <= 65504:
            raise ValueError(f"Invalid NVFP4 calibration maximum for {key}: {maximum}")
        packed, blocks, global_weight = pack_weights(torch.from_numpy(weight).to(self.device))
        w = graph.packed(packed, weight.shape, trt.fp4)
        scales = graph.packed(blocks, blocks.shape, trt.fp8)
        matrix = self.dequantize(graph.net, w, scales, graph.constant(global_weight))
        global_activation = graph.constant(np.array([max(maximum, 0.01) / (FP4_MAX * FP8_MAX)], dtype=np.float16))
        dynamic = graph.net.add_dynamic_quantize(rows, 1, BLOCK, trt.fp4, trt.fp8)
        dynamic.set_input(1, global_activation)
        inputs = self.dequantize(graph.net, dynamic.get_output(0), dynamic.get_output(1), global_activation)
        return inputs, matrix
