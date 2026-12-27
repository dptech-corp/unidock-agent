"""Optional FP16 inference for the five bundled GNINA pose networks.

Instantiate Fast once for an immutable evaluation ensemble. Call it inside
torch.no_grad() and CUDA FP16 autocast, on the device used for gridding.
Convolutions stay in cuDNN. Fused kernels target finite NCDHW density grids
only and produce no gradients or affinity predictions.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _input_pool(X, Max, Avg, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Fold N, C and pooled depth. Consecutive outputs on a row read pairs.
    p = (i // 576) * 4608 + ((i // 24) % 24) * 96 + (i % 24) * 2
    total = tl.full((BLOCK,), 0, tl.float32)
    largest = tl.full((BLOCK,), -float("inf"), tl.float32)
    for k in tl.static_range(8):
        v = tl.load(X + p + (k // 4) * 2304 + ((k // 2) % 2) * 48 + (k % 2))
        total = total + v
        largest = tl.where(v > largest, v, largest)
    tl.store(Max + i, largest)
    tl.store(Avg + i, total * 0.125)


def fused_pool(grids):
    """Accumulate FP32 as in PyTorch pooling and cast to the autocast convolution input dtype."""
    if (
        grids.ndim != 5
        or grids.shape[1:] != (28, 48, 48, 48)
        or grids.dtype != torch.float32
        or not grids.is_cuda
        or not grids.is_contiguous()
        or grids.requires_grad
    ):
        raise ValueError("Expected contiguous CUDA inference grids of shape (N,28,48,48,48), dtype float32")
    n = grids.size(0)
    if not 1 <= n <= 693:
        raise ValueError("Expected 1 to 693 poses for 32-bit grid indexing")
    mx = grids.new_empty((n, 28, 24, 24, 24), dtype=torch.float16)
    avg = torch.empty_like(mx)
    # 28 * 24 ** 3 is a multiple of 256.
    if n:
        with torch.cuda.device(grids.device):
            _input_pool[(mx.numel() // 256,)](grids, mx, avg, BLOCK=256)
    return mx, avg


@triton.jit
def _affine(
    X0,
    X1,
    X2,
    X3,
    X4,
    Bias,
    Stats,
    Y,
    S: tl.constexpr,
    C0: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
    APPLY: tl.constexpr,
):
    i = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.program_id(1)
    n = tl.program_id(2)
    # X0 holds 32 channels. Each successive convolution contributes 16.
    # One program handles a contiguous spatial slab for a single channel.
    addr = (n * 16 + (c - C0) % 16) * S + i
    if c < C0:
        x = tl.load(X0 + (n * C0 + c) * S + i)
    elif c < C0 + 16:
        x = tl.load(X1 + addr)
    elif c < C0 + 32:
        x = tl.load(X2 + addr)
    elif c < C0 + 48:
        x = tl.load(X3 + addr)
    else:
        x = tl.load(X4 + addr)
    b = tl.load(Bias + c)
    # Reproduce FP16 bias addition and ReLU before FP32 normalization.
    x = tl.maximum(x + b, 0.0).to(tl.float16)
    if APPLY:
        m = tl.load(Stats + c)
        w = tl.load(Stats + C + c)
        inv = tl.load(Stats + 2 * C + c)
        shift = tl.load(Stats + 3 * C + c)
        # Preserve the multiply then FMA order of cuDNN eval BN on NCDHW.
        # Folding this expression into an affine scale and shift changes logits.
        t = (x.to(tl.float32) - m) * w
        x = tl.fma(t, inv, shift).to(tl.float16)
    tl.store(Y + (n * C + c) * S + i, x)


def _concat(xs, bias, stats=None):
    x = xs[0]
    batch = x.size(0)
    channels = 32 + 16 * (len(xs) - 1)
    out = x.new_empty((batch, channels, 24, 24, 24))
    # Pad unused arguments with the first tensor, which remains live.
    _affine[(24**3 // 512, channels, batch)](
        *(xs + [x] * (5 - len(xs))),
        bias,
        stats if stats is not None else bias,
        out,
        24**3,
        32,
        channels,
        512,
        stats is not None,
        num_warps=4,
    )
    return out


@triton.jit
def _pool_post(X, Bias, Y, S: tl.constexpr, C: tl.constexpr, MAX: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    out = tl.full((R,), -float("inf") if MAX else 0.0, tl.float32)
    ch = (i // (S * S * S)) % C
    p = (i // (S * S)) * (8 * S * S) + ((i // S) % S) * 4 * S + i % S * 2
    b = tl.load(Bias + ch)
    for k in tl.static_range(8):
        v = tl.load(X + p + (k // 4) * 4 * S * S + ((k // 2) % 2) * 2 * S + k % 2)
        if MAX:
            out = tl.maximum(out, v)
        else:
            out = out + tl.maximum((v + b).to(tl.float16), 0.0).to(tl.float32)
    if MAX:
        out = tl.maximum(out + b.to(tl.float32), 0.0)
    else:
        out = out * 0.125
    tl.store(Y + i, out)


@triton.jit
def _bias_relu(X, Bias, Y, S: tl.constexpr, C: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    v = tl.load(X + i)
    b = tl.load(Bias + (i // S) % C)
    tl.store(Y + i, tl.maximum(v + b, 0.0))


def _activate(x, bias, mode):
    b, c, d, _, _ = x.shape
    if mode == "relu":
        y = torch.empty_like(x)
        _bias_relu[(y.numel() // 512,)](x, bias, y, d**3, c, 512)
    else:
        s = d // 2
        y = x.new_empty((b, c, s, s, s))
        _pool_post[(y.numel() // 256,)](x, bias, y, s, c, mode == "max", 256)
    return y


class _Dense:
    @torch.no_grad()
    def __init__(self, model):
        self.model = model
        block = model.layers[0]
        self.weights = [layer.weight.half() for layer in [model.data_enc_init_conv, *block.layers[1::2]]]
        self.bias = torch.cat([layer.bias for layer in [model.data_enc_init_conv, *block.layers[1::2]]]).half()
        self.stats = [
            torch.stack([bn.running_mean, bn.weight, torch.rsqrt(bn.running_var + bn.eps), bn.bias])
            for bn in block.layers[::2]
        ]
        self.bottlenecks = [(l.weight.half(), l.bias.half()) for l in (model.layers[1], model.layers[4])]

    def __call__(self, x):
        # Delay each bias and ReLU until the following normalization. This
        # avoids separately concatenating all the intermediate 24³ activations.
        xs = [F.conv3d(x, self.weights[0], padding=1)]
        for weight, stats in zip(self.weights[1:], self.stats):
            xs.append(F.conv3d(_concat(xs, self.bias, stats), weight, padding=1))
        x = _concat(xs, self.bias)
        for j, (weight, bias) in enumerate(self.bottlenecks):
            x = _activate(F.conv3d(x, weight), bias, "max")
            x = self.model.layers[3 * (j + 1)](x)
        features = F.max_pool3d(x, kernel_size=x.size()[2:]).view(*x.size()[:2])
        return self.model.pose_output(features)


class _Default:
    @torch.no_grad()
    def __init__(self, model):
        self.model = model
        self.layers = [
            (layer.weight.half(), layer.bias.half(), layer.padding)
            for layer in model.layers
            if isinstance(layer, torch.nn.Conv3d)
        ]

    def __call__(self, x):
        for i, (weight, bias, padding) in enumerate(self.layers):
            x = _activate(F.conv3d(x, weight, padding=padding), bias, "avg" if i in (1, 3) else "relu")
        return self.model.pose_output(x.view(len(x), -1))


class Fast:
    """Return the five pose-logit tensors in the original ensemble order."""

    def __init__(self, models):
        names = [type(m).__name__ for m in models]
        if names != ["Dense", "Default2018", "Dense", "Default2018", "Default2018"]:
            raise ValueError("Expected the bundled five-model ensemble in its original order")
        self.device = models[0].pose_output.weight.device
        if self.device.type != "cuda" or any(m.training or m.pose_output.weight.device != self.device for m in models):
            raise ValueError("Expected evaluation models on one CUDA device")
        self.networks = [_Dense(m) if name == "Dense" else _Default(m) for m, name in zip(models, names)]

    @torch.no_grad()
    def __call__(self, grids):
        if grids.device != self.device:
            raise ValueError("Models and grids must be on the same GPU")
        with torch.cuda.device(self.device), torch.autocast("cuda", dtype=torch.float16):
            mx, av = fused_pool(grids)
            return [net(mx if isinstance(net, _Dense) else av) for net in self.networks]
