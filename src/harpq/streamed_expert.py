"""A Mixtral expert linear driven only by already-routed CUDA activations."""
import torch

from .routed_experts import expert_spans
from .streamed_tinyllama import PacketLinear


class RoutedPacketLinear(torch.nn.Module):
    def __init__(self, name, rows, cols, owner):
        super().__init__()
        self.packet = PacketLinear(name, rows, cols, owner)

    def forward(self, x):
        p = self.packet
        if (x.ndim != 2 or x.shape[1] != p.cols or not x.is_cuda or
                x.dtype != torch.float32 or x.device.index != p.owner.session.device or
                not torch.is_inference_mode_enabled()):
            raise ValueError('expected routed CUDA FP32 inference rows')
        if not x.shape[0]:
            # Some Transformers versions call all experts even for zero selected tokens.
            return x.new_empty((0,p.rows))
        outputs = []
        for lo,hi in expert_spans(x.shape[0]):
            outputs.append(p(x[lo:hi].contiguous().unsqueeze(0)).squeeze(0))
        return outputs[0] if len(outputs)==1 else torch.cat(outputs,dim=0)
