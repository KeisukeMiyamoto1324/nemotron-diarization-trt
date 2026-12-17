# pyright: reportAttributeAccessIssue=false
import hashlib
import json
import os
from collections import OrderedDict
from pathlib import Path
from tempfile import NamedTemporaryFile

import tensorrt as trt
import torch
from filelock import FileLock
from safetensors import safe_open

from .models import Checkpoint
from .network import MAX_FRAMES, Network, embed, encode
from .nvfp4 import NVFP4

LOGGER = trt.Logger(trt.Logger.WARNING)
ENGINE_VERSION = 1


def atomic_write(path: Path, data: bytes | memoryview) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def cached_plan(
    checkpoint: Checkpoint,
    kind: str,
    max_batch: int,
    device: torch.device,
    cache_dir: Path,
    calibration: Path | None,
) -> Path:
    gpu = torch.cuda.get_device_properties(device)
    key = (
        ENGINE_VERSION,
        checkpoint.digest,
        kind,
        max_batch,
        trt.__version__,
        torch.version.cuda,
        str(gpu.uuid),
        hashlib.sha256(calibration.read_bytes()).hexdigest() if calibration is not None else None,
    )
    directory = cache_dir / hashlib.sha256(json.dumps(key).encode()).hexdigest()[:32]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{kind}.plan"
    with FileLock(str(target) + ".lock"), torch.cuda.device(device):
        if target.exists():
            return target
        builder = trt.Builder(LOGGER)
        net = builder.create_network()
        quantizer = NVFP4(calibration, checkpoint.digest, device) if calibration is not None else None
        with safe_open(checkpoint.path / "model.safetensors", framework="np") as weights:
            graph = Network(net, weights, quantizer)
            if kind == "embed":
                embed(graph)
                shapes = {"features": lambda b, t: (b, t, 1024)}
                samples = ((1, 1), (min(4, max_batch), 128), (max_batch, 384))
            else:
                encode(graph, checkpoint.config)
                shapes = {
                    "embeddings": lambda b, t: (b, t, 512),
                    "attention_lengths": lambda b, t: (b,),
                    "conv_mask": lambda b, t: (b, t, 1),
                    "cos": lambda b, t: (b, t, 32),
                    "sin": lambda b, t: (b, t, 32),
                }
                samples = ((1, 8), (min(4, max_batch), 384), (max_batch, MAX_FRAMES))
            profile = builder.create_optimization_profile()
            for name, shape in shapes.items():
                profile.set_shape(name, *(shape(*sample) for sample in samples))
            config = builder.create_builder_config()
            config.add_optimization_profile(profile)
            config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
            config.builder_optimization_level = 3
            config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
            timing_path = directory / "tactics.timing"
            timing = config.create_timing_cache(timing_path.read_bytes() if timing_path.is_file() else b"")
            config.set_timing_cache(timing, ignore_mismatch=False)
            plan = builder.build_serialized_network(net, config)
            if plan is None:
                raise RuntimeError(f"TensorRT could not build the {kind} engine")
            atomic_write(timing_path, memoryview(config.get_timing_cache().serialize()))
            atomic_write(target, memoryview(plan))
    return target


class Execution:
    def __init__(self, engine: trt.ICudaEngine) -> None:
        self.context = engine.create_execution_context(trt.ExecutionContextAllocationStrategy.ON_PROFILE_CHANGE)
        if self.context is None:
            raise RuntimeError("TensorRT could not allocate an execution context")
        self.graph: torch.cuda.CUDAGraph | None = None
        self.output: torch.Tensor | None = None
        self.inputs: dict[str, torch.Tensor] = {}

    def enqueue(self, stream: torch.cuda.Stream) -> None:
        if not self.context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT enqueue failed")

    def bind(self, inputs: dict[str, torch.Tensor], output_name: str, output: torch.Tensor) -> None:
        for name, value in inputs.items():
            if not self.context.set_input_shape(name, tuple(value.shape)):
                raise ValueError(f"TensorRT rejected {name} tensor shape {tuple(value.shape)}")
            if not self.context.set_tensor_address(name, value.data_ptr()):
                raise RuntimeError(f"TensorRT could not bind {name}")
        if not self.context.set_tensor_address(output_name, output.data_ptr()):
            raise RuntimeError(f"TensorRT could not bind {output_name}")


class Engine:
    def __init__(self, path: Path, device: torch.device, cuda_graphs: bool) -> None:
        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not load {path}")
        self.device = device
        self.output_name = "logits" if path.stem == "encode" else "embeddings"
        self.graph_slots = 4 if cuda_graphs and self.output_name == "logits" else 0
        self.eager = Execution(self.engine)
        self.graphs: OrderedDict[tuple[int, ...], Execution] = OrderedDict()
        self.persistent_graphs: dict[tuple[int, ...], Execution] = {}
        self.seen: OrderedDict[tuple[int, ...], None] = OrderedDict()

    def _output_shape(self, inputs: dict[str, torch.Tensor]) -> tuple[int, int, int]:
        if self.output_name == "logits":
            batch, width, _ = inputs["embeddings"].shape
            return batch, width * 8, 8
        batch, width, _ = inputs["features"].shape
        return batch, width, 512

    def capture(self, inputs: dict[str, torch.Tensor], *, persistent: bool = False) -> Execution:
        shape = self._output_shape(inputs)
        stream = torch.cuda.current_stream(self.device)
        execution = Execution(self.engine)
        execution.inputs = {name: value.clone() for name, value in inputs.items()}
        execution.output = torch.empty(shape, dtype=torch.float16, device=self.device)
        execution.bind(execution.inputs, self.output_name, execution.output)
        execution.enqueue(stream)
        execution.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(execution.graph, stream=stream):
            execution.enqueue(stream)
        if persistent:
            self.persistent_graphs[shape] = execution
        else:
            self.graphs[shape] = execution
        return execution

    def run(self, inputs: dict[str, torch.Tensor], *, online: bool = False) -> torch.Tensor:
        shape = self._output_shape(inputs)
        stream = torch.cuda.current_stream(self.device)
        execution = self.persistent_graphs.get(shape) if online else self.graphs.get(shape)
        if execution is not None and not online:
            self.graphs.move_to_end(shape)
        if execution is None and self.graph_slots and not online:
            if shape in self.seen and len(self.graphs) < self.graph_slots:
                execution = self.capture(inputs)
            else:
                self.seen[shape] = None
                if len(self.seen) > 32:
                    self.seen.popitem(last=False)
        if execution is None:
            output = torch.empty(shape, dtype=torch.float16, device=self.device)
            self.eager.bind(inputs, self.output_name, output)
            self.eager.enqueue(stream)
            return output
        assert execution.graph is not None and execution.output is not None
        for name, value in inputs.items():
            execution.inputs[name].copy_(value)
        execution.graph.replay()
        return execution.output
