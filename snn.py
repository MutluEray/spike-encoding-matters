"""Spiking networks of E23. One main network and two yardstick networks of the same size.

Neuron: u = leak * v + input;  spike if u >= 1;  v = u - spike.
The gradient is written out by hand (backpropagation through time with a fast-sigmoid
slope), which gives the same result as automatic differentiation but runs faster on a CPU.
Hidden layers have no bias: a bias would fire neurons without any input spike.
"""
import torch
import torch.nn as nn

HIDDEN_LEAK = 0.95    # about 20 steps
READOUT_LEAK = 0.99   # about 100 steps
SLOPE = 10.0
NETS = {"wide": (128,), "deep": (42, 42), "recurrent": (42,)}


class LIF(torch.autograd.Function):
    """drive [batch, time, n], optional recurrent weights R [n, n] -> spikes of the same shape."""

    @staticmethod
    def forward(ctx, drive, leak, R=None):
        x = drive.transpose(0, 1)
        U, S = torch.empty_like(x), torch.empty_like(x)
        v = torch.zeros_like(x[0])
        s = torch.zeros_like(x[0])
        for t in range(len(x)):
            u = leak * v + x[t]
            if R is not None:
                u = u + s @ R
            s = (u >= 1).to(u.dtype)
            v = u - s
            U[t], S[t] = u, s
        ctx.save_for_backward(U, S, R)
        ctx.leak = leak
        return S.transpose(0, 1)

    @staticmethod
    def backward(ctx, g):
        U, S, R = ctx.saved_tensors
        g = g.transpose(0, 1)
        H = 1 / (1 + SLOPE * (U - 1).abs()) ** 2
        D = torch.empty_like(U)
        nxt = torch.zeros_like(U[0])
        for t in range(len(U) - 1, -1, -1):
            a = ctx.leak * nxt
            gs = g[t] if R is None else g[t] + nxt @ R.T
            nxt = a + (gs - a) * H[t]
            D[t] = nxt
        gR = None if R is None else torch.einsum("tbi,tbj->ij", S[:-1], D[1:])
        return D.transpose(0, 1), None, gR


def scale_to(module_weight, count, target, lo=1e-3, hi=1e3, steps=25):
    """Scale initial weights so that count() is close to target. Label-free, same rule everywhere."""
    w0 = module_weight.detach().clone()
    for _ in range(steps):
        mid = (lo * hi) ** 0.5
        with torch.no_grad():
            module_weight.copy_(w0 * mid)
            c = count()
        if c < target:
            lo = mid
        else:
            hi = mid


class Net(nn.Module):
    def __init__(self, kind, n_in=16, n_out=4, steps=240):
        super().__init__()
        sizes = NETS[kind]
        self.layers = nn.ModuleList()
        for n in sizes:
            self.layers.append(nn.Linear(n_in, n, bias=False))
            n_in = n
        self.R = nn.Parameter(torch.randn(n_in, n_in) * 0.1 / n_in ** 0.5) if kind == "recurrent" else None
        self.out = nn.Linear(n_in, n_out, bias=False)
        t = torch.arange(steps)
        self.register_buffer("K", torch.tril(READOUT_LEAK ** (t[:, None] - t[None]).clamp(min=0).float()))

    def hidden(self, x, upto=None):
        counts = []
        for i, layer in enumerate(self.layers):
            x = LIF.apply(layer(x), HIDDEN_LEAK, self.R if i == len(self.layers) - 1 else None)
            counts.append(x.sum((1, 2)))
            if i == upto:
                break
        return x, counts

    def forward(self, x):
        h, counts = self.hidden(x)
        return torch.einsum("ts,bsk->btk", self.K, self.out(h)), counts

    def data_scale(self, x, per_neuron=10.0):
        """Start every hidden layer at about 10 spikes per neuron and trial."""
        for i, layer in enumerate(self.layers):
            n = layer.weight.shape[0]
            scale_to(layer.weight, lambda: self.hidden(x, i)[1][i].mean().item() / n, per_neuron)
        with torch.no_grad():
            self.out.weight.mul_(0.1)
