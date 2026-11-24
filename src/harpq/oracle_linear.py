"""Correctness oracle only: one dense GPU weight buffer shared by all projections."""
import torch


class OneMatrixOracle:
    def __init__(self, source):
        self.source = source
        self.stream = torch.cuda.current_stream()
        self.weight_buffer = torch.empty(source.max_dense_bytes // 4,
                                         device=self.stream.device, dtype=torch.float32)

    def linear(self, name, x, prefix):
        if (not torch.is_inference_mode_enabled() or x.device != self.weight_buffer.device
                or x.dtype != torch.float32 or torch.is_autocast_enabled()):
            raise ValueError('one-matrix oracle requires CUDA FP32 inference')
        # The next upload may overwrite the previous projection only after its GEMM.
        if torch.cuda.current_stream(x.device) != self.stream:
            raise RuntimeError('one-matrix oracle must stay on its creation stream')
        dense = torch.from_numpy(self.source.decode(name, prefix))
        weight = self.weight_buffer[:dense.numel()].view_as(dense)
        weight.copy_(dense, non_blocking=False)
        return torch.nn.functional.linear(x, weight)


class OracleLinear(torch.nn.Module):
    def __init__(self, name, pilot):
        super().__init__()
        self.name = name
        self.pilot = pilot

    def forward(self, x):
        state = self.pilot
        state.names.append(self.name)
        return state.one_matrix.linear(self.name, x, state.prefix)
