"""One-step objectives and a learned local-time projective diffusion."""

import math
import torch
from scipy.special import hyp1f1
from torch import nn

GAMMA, WEIGHT, EPS = 4., 0.15, 0.08
LATENT, WIDTH, CLOCK_STEPS = 16, 96, 32


def unit(z):
    return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def inner(x, y):
    return (x.conj() * y).sum(-1, keepdim=True)


def horizontal(x, v):
    return v - x * inner(x, v)


def exp_map(x, v):
    length = v.norm(dim=-1, keepdim=True)
    return unit(torch.cos(length) * x + torch.sinc(length / math.pi) * v)


def log_map(x, y):
    overlap = inner(x, y)
    aligned = y * (overlap.conj() / overlap.abs().clamp_min(1e-12))
    tangent = horizontal(x, aligned)
    size = tangent.norm(dim=-1, keepdim=True)
    return tangent * (torch.atan2(size, overlap.abs()) / size.clamp_min(1e-12))


def complex_noise(batch, d):
    return torch.view_as_complex(torch.randn(batch, d, 2))


def overlap(a, b):
    return (a @ b.conj().T).abs().square()


def features(x, ops):
    return torch.einsum("bi,oij,bj->bo", x.conj(), ops, x).real


def product(a, b):
    return a @ b.T / a.shape[1]


def kernel(x, y, mx, my):
    return torch.exp(GAMMA * (overlap(x, y) - 1)) + WEIGHT * (1 + product(mx, my))


def gram(x, y, mx, my):
    return overlap(x, y) + WEIGHT * product(mx, my)


class Generator(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.net = nn.Sequential(nn.Linear(LATENT, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH),
                                 nn.SiLU(), nn.Linear(WIDTH, 2*d))

    def forward(self, z):
        return unit(torch.view_as_complex(self.net(z).reshape(-1, self.d, 2)))

    def sample(self, count, steps=1):
        return self(torch.randn(count, LATENT))


def augment_query(x):
    # Each selected query has Haar marginal. Apply a unitary to the prediction
    # so its Jacobian survives; one random unitary is shared within the batch.
    selected = torch.rand(len(x)) < EPS
    if not selected.any():
        return x
    d = x.shape[1]
    u, r = torch.linalg.qr(complex_noise(d, d))
    diag = r.diagonal()
    u = u * (diag / diag.abs().clamp_min(1e-12))
    return torch.where(selected[:, None], x @ u.T, x)


def kernel_loss(method, x, reference, target, ops):
    x = augment_query(x)
    q = x.detach().requires_grad_(True) if method == "drift" else x
    mq = features(q, ops)
    mp, mn = features(target, ops), features(reference, ops)
    # Analytically integrate the shared Haar component of the two references.
    d = q.shape[1]
    uniform = math.exp(-GAMMA) * float(hyp1f1(1, d, GAMMA)) + WEIGHT
    pos = (1-EPS) * kernel(q, target, mq, mp).mean(1) + EPS * uniform
    neg = (1-EPS) * kernel(q, reference, mq, mn).mean(1) + EPS * uniform
    if method == "mmd":
        # Independent model references, stopped on this side. Symmetry supplies
        # the second derivative contribution in the population MMD gradient.
        return 2 * (neg - pos).mean()
    field, = torch.autograd.grad((pos.log() - neg.log()).sum(), q)
    with torch.no_grad():
        destination = exp_map(q, 0.2 * horizontal(q, field))
    return (1 - inner(x, destination).abs().square()).mean()


def attraction_loss(x, target, ops):
    # Algorithm 2, Euclidean projector+observable features. Gram identities
    # compute the same frozen displacement without materializing d*d features.
    anchors = torch.cat([target, x.detach()])
    ma = features(anchors, ops)
    mx = features(x, ops)
    cross = gram(x, anchors, mx, ma)
    b = len(target)
    with torch.no_grad():
        all_gram = gram(anchors, anchors, ma, ma)
        diagonal = all_gram.diagonal()
        dist = (diagonal[b:, None] + diagonal[None, :] - 2*all_gram[b:]).clamp_min(0).sqrt()
        rows = torch.arange(len(x))
        dist[rows, b+rows] = 0.
        scale = dist.mean().clamp_min(1e-6)
        weights = torch.zeros_like(dist)
        for temp in (.02, .05, .2):
            logits = -dist / (scale * temp)
            logits[rows, b+rows] = -torch.inf
            a = (logits.softmax(0) * logits.softmax(1)).sqrt()
            p, n = a[:, :b], a[:, b:]
            coeff = torch.cat([p * n.sum(1, keepdim=True), -n * p.sum(1, keepdim=True)], 1)
            rms = ((coeff @ all_gram * coeff).sum(1).mean().clamp_min(1e-16)).sqrt()
            weights += coeff / (3 * rms * scale)
    return -(cross * weights).sum(1).mean()


class Diffusion(nn.Module):
    """Zero-drift FS Brownian motion, incremental DSM teacher and reverse SDE."""
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.net = nn.Sequential(nn.Linear(2*d + 5, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH),
                                 nn.SiLU(), nn.Linear(WIDTH, 2*d))

    def clock(self, t):
        # In this FS convention the first nonconstant heat mode decays as
        # exp(-2*d*tau). Terminal residual at continuous time is exp(-7).
        return 7 / (2*self.d) * t**2

    def score(self, x, t):
        t = torch.as_tensor(t, dtype=torch.float32).expand(len(x), 1)
        time = torch.cat([t, (math.pi*t).sin(), (math.pi*t).cos(),
                          (2*math.pi*t).sin(), (2*math.pi*t).cos()], 1)
        inputs = torch.cat([torch.view_as_real(x).flatten(1) * math.sqrt(self.d), time], 1)
        raw = torch.view_as_complex(self.net(inputs).reshape(-1, self.d, 2))
        return horizontal(x, raw) / self.clock(t).sqrt().clamp_min(1e-6)

    def loss(self, data):
        phase = torch.exp(2j * math.pi * torch.rand(len(data), 1))
        x = data * phase
        k = int(torch.randint(1, CLOCK_STEPS+1, ()).item())
        with torch.no_grad():
            for j in range(1, k+1):
                prev = x
                dtau = self.clock(j/CLOCK_STEPS) - self.clock((j-1)/CLOCK_STEPS)
                x = exp_map(prev, math.sqrt(dtau) * horizontal(prev, complex_noise(*prev.shape)))
            teacher = log_map(x, prev) / dtau
        return dtau * (self.score(x, k/CLOCK_STEPS) - teacher).abs().square().mean()

    def sample(self, count, steps=CLOCK_STEPS):
        x = unit(complex_noise(count, self.d))
        for j in range(steps, 0, -1):
            dtau = self.clock(j/steps) - self.clock((j-1)/steps)
            noise = horizontal(x, complex_noise(count, self.d))
            x = exp_map(x, dtau * self.score(x, j/steps) + math.sqrt(dtau)*noise)
        return x
