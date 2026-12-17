# pyright: reportAttributeAccessIssue=false
from typing import Any

import numpy as np
import tensorrt as trt
from tensorrt import ITensor as Tensor

from .nvfp4 import NVFP4

TOWER = "model.audio_tower."
HIDDEN = 512
MELS_PER_EMBED = 8
STACKED_MELS = 1024
MAX_FRAMES = 704


class Network:
    def __init__(self, net: trt.INetworkDefinition, weights: Any, quantizer: NVFP4 | None = None) -> None:
        self.net = net
        self.weights = weights
        self.quantizer = quantizer
        self.arrays: list[np.ndarray] = []

    def constant(self, value: np.ndarray) -> Tensor:
        value = np.ascontiguousarray(value)
        self.arrays.append(value)
        return self.net.add_constant(value.shape, value).get_output(0)

    def packed(self, value: np.ndarray, shape: tuple[int, ...], dtype: trt.DataType) -> Tensor:
        value = np.ascontiguousarray(value)
        self.arrays.append(value)
        weights = trt.Weights(dtype, value.ctypes.data, int(np.prod(shape)))
        return self.net.add_constant(shape, weights).get_output(0)

    def weight(self, key: str) -> np.ndarray:
        return self.weights.get_tensor(key)

    def op(self, left: Tensor, right: Tensor, op: trt.ElementWiseOperation) -> Tensor:
        return self.net.add_elementwise(left, right, op).get_output(0)

    def add(self, left: Tensor, right: Tensor) -> Tensor:
        return self.op(left, right, trt.ElementWiseOperation.SUM)

    def mul(self, left: Tensor, right: Tensor) -> Tensor:
        return self.op(left, right, trt.ElementWiseOperation.PROD)

    def reshape(self, x: Tensor, *shape: int) -> Tensor:
        layer = self.net.add_shuffle(x)
        layer.reshape_dims = shape
        return layer.get_output(0)

    def permute(self, x: Tensor, *order: int) -> Tensor:
        layer = self.net.add_shuffle(x)
        layer.first_transpose = order
        return layer.get_output(0)

    def concat(self, *tensors: Tensor, axis: int) -> Tensor:
        layer = self.net.add_concatenation(tensors)
        layer.axis = axis
        return layer.get_output(0)

    def gather(self, x: Tensor, indices: np.ndarray, axis: int) -> Tensor:
        return self.net.add_gather(x, self.constant(indices.astype(np.int32)), axis).get_output(0)

    def dense(self, x: Tensor, *keys: str, bias: bool = True, quantize: bool = True) -> Tensor:
        shape = self.net.add_shape(x).get_output(0)
        weight = np.concatenate([self.weight(key + ".weight") for key in keys])
        rows = self.reshape(x, -1, weight.shape[1])
        if self.quantizer is not None and quantize:
            rows, matrix = self.quantizer.project(self, rows, weight, keys[0])
        else:
            matrix = self.constant(weight.astype(np.float16))
        layer = self.net.add_matrix_multiply(rows, trt.MatrixOperation.NONE, matrix, trt.MatrixOperation.TRANSPOSE)
        layer.name = keys[0]
        result = layer.get_output(0)
        if bias:
            b = np.concatenate([self.weight(key + ".bias") for key in keys])
            result = self.add(result, self.constant(b[None].astype(np.float16)))
        dims = self.concat(
            self.gather(shape, np.array([0, 1]), 0),
            self.constant(np.array([weight.shape[0]], dtype=np.int64)),
            axis=0,
        )
        shuffle = self.net.add_shuffle(result)
        shuffle.set_input(1, dims)
        return shuffle.get_output(0)

    def norm(self, x: Tensor, key: str) -> Tensor:
        scale = self.constant(self.weight(key + ".weight")[None, None].astype(np.float16))
        bias = self.constant(self.weight(key + ".bias")[None, None].astype(np.float16))
        layer = self.net.add_normalization(x, scale, bias, 1 << 2)
        layer.epsilon = 1e-5
        return layer.get_output(0)

    def rotate(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        return self.net.add_rotary_embedding(x, cos, sin, False, 0).get_output(0)

    def activation(self, x: Tensor, kind: trt.ActivationType) -> Tensor:
        return self.net.add_activation(x, kind).get_output(0)


def embed(graph: Network) -> None:
    features = graph.net.add_input("features", trt.float16, (-1, -1, STACKED_MELS))
    x = graph.dense(features, TOWER + "embedder.projection", bias=False, quantize=False)
    x.name = "embeddings"
    graph.net.mark_output(x)


def encode(graph: Network, config: dict) -> None:
    net = graph.net
    x = net.add_input("embeddings", trt.float16, (-1, -1, HIDDEN))
    lengths = net.add_input("attention_lengths", trt.int32, (-1,))
    keep = net.add_input("conv_mask", trt.float16, (-1, -1, 1))
    cos = net.add_input("cos", trt.float16, (-1, -1, 32))
    sin = net.add_input("sin", trt.float16, (-1, -1, 32))
    x = graph.norm(x, TOWER + "input_layer_norm")
    for index in range(config["audio_config"]["num_hidden_layers"]):
        layer = TOWER + f"layers.{index}."
        attn = layer + "self_attn."
        y = graph.norm(x, layer + "layer_norm1")
        qkv = graph.dense(y, *(attn + key + "_proj" for key in "qkv"), bias=False)
        heads = graph.permute(graph.reshape(qkv, 0, 0, 24, 64), 0, 2, 1, 3)
        q, k, v = (graph.gather(heads, np.arange(offset, offset + 8), 1) for offset in (0, 8, 16))
        q = graph.rotate(q, cos, sin)
        k = graph.rotate(k, cos, sin)
        # TensorRT attention consumes pre-scaled Q.
        q = graph.mul(q, graph.constant(np.array([[[[0.125]]]], dtype=np.float16)))
        attention = net.add_attention_v2(q, k, v, trt.AttentionNormalizationOp.SOFTMAX, trt.CausalMaskKind.NONE)
        attention.name = f"attention_{index}"
        attention.key_value_lengths = lengths
        y = graph.reshape(graph.permute(attention.get_output(0), 0, 2, 1, 3), 0, 0, HIDDEN)
        x = graph.add(x, graph.dense(y, attn + "o_proj"))
        y = graph.norm(x, layer + "layer_norm2")
        y = graph.activation(graph.dense(y, layer + "mlp.fc1"), trt.ActivationType.GELU_ERF)
        x = graph.add(x, graph.dense(y, layer + "mlp.fc2"))
    x = graph.norm(x, TOWER + "layer_norm")
    x = graph.dense(x, "model.proj", quantize=False)
    x = graph.mul(x, keep)
    x = graph.permute(graph.reshape(x, 0, 0, 192, 1), 0, 2, 1, 3)
    kernel = graph.weight("model.upsampler.conv.weight").astype(np.float16)[..., None]
    bias = graph.weight("model.upsampler.conv.bias").astype(np.float16)
    graph.arrays.extend((kernel, bias))
    layer = net.add_convolution_nd(x, kernel.shape[0], (3, 1), trt.Weights(kernel), trt.Weights(bias))
    layer.padding_nd = (1, 0)
    x = graph.reshape(graph.permute(layer.get_output(0), 0, 2, 1, 3), 0, -1, 192)
    x = graph.activation(x, trt.ActivationType.RELU)
    x = graph.dense(x, "classifier.dense", quantize=False)
    x = graph.activation(x, trt.ActivationType.RELU)
    x = graph.dense(x, "classifier.out_proj", quantize=False)
    x.name = "logits"
    net.mark_output(x)
