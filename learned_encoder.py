"""The learned spike encoder of E23: a causal convolution into 16 spiking neurons.

Same grid as the fixed encoders: [trials, 240, 8] in, [trials, 240, 16] out, values 0 or 1.
It is trained together with the network; the spike target enters as a penalty.
"""
import torch.nn as nn
import torch.nn.functional as F

from snn import LIF, scale_to

KERNELS = (4, 8, 16, 32)


class LearnedEncoder(nn.Module):
    def __init__(self, kernel, n_in=8, n_out=16, leak=0.9):
        super().__init__()
        self.kernel, self.leak = kernel, leak
        self.conv = nn.Conv1d(n_in, n_out, kernel, bias=False)
        self.mults_per_step = kernel * n_in * n_out

    def forward(self, x):
        drive = self.conv(F.pad(x.transpose(1, 2), (self.kernel - 1, 0))).transpose(1, 2)
        return LIF.apply(drive, self.leak)

    def data_scale(self, x, budget):
        scale_to(self.conv.weight, lambda: self(x).sum((1, 2)).mean().item(), budget)


def spike_penalty(spikes, budget):
    """Squared relative miss of the batch mean spike count."""
    return (spikes.sum((1, 2)).mean() / budget - 1) ** 2
