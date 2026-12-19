"""Imitation policies: k-nearest-neighbours, ridge regression and an MLP.

All policies share the same interface:
    fit(X, Y)            supervised regression on (observation, expert action) pairs
    predict(X) -> Y      batched inference (NumPy only -> cheap inside rollout workers)
    state() / load()     plain-dict serialisation (pickle-able, used to ship to workers)
"""

from __future__ import annotations

import time

import numpy as np


class Normalizer:
    def __init__(self, X: np.ndarray | None = None):
        if X is not None:
            self.mu = X.mean(0).astype(np.float32)
            self.sd = (X.std(0) + 1e-3).astype(np.float32)

    def __call__(self, X):
        return (X - self.mu) / self.sd

    def state(self):
        return dict(mu=self.mu, sd=self.sd)

    @classmethod
    def load(cls, s):
        n = cls()
        n.mu, n.sd = s["mu"], s["sd"]
        return n


class Policy:
    kind = "base"

    def predict(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.clip(self.predict(x[None])[0], -1.0, 1.0)


# --------------------------------------------------------------------------- kNN
class KNNPolicy(Policy):
    kind = "knn"

    def __init__(self, k: int = 5, max_points: int = 60_000, seed: int = 0):
        self.k, self.max_points, self.seed = k, max_points, seed

    def fit(self, X, Y, **_):
        rng = np.random.default_rng(self.seed)
        if len(X) > self.max_points:
            idx = rng.choice(len(X), self.max_points, replace=False)
            X, Y = X[idx], Y[idx]
        self.norm = Normalizer(X)
        self.X = self.norm(X).astype(np.float32)
        self.Y = Y.astype(np.float32)
        self.X2 = (self.X**2).sum(1)
        return {}

    def predict(self, X):
        Z = self.norm(X).astype(np.float32)
        d2 = self.X2[None, :] - 2 * Z @ self.X.T
        nn = np.argpartition(d2, self.k, axis=1)[:, : self.k]
        return self.Y[nn].mean(1)

    def state(self):
        return dict(kind=self.kind, k=self.k, norm=self.norm.state(), X=self.X, Y=self.Y)

    @classmethod
    def load(cls, s):
        p = cls(s["k"])
        p.norm = Normalizer.load(s["norm"])
        p.X, p.Y = s["X"], s["Y"]
        p.X2 = (p.X**2).sum(1)
        return p


# --------------------------------------------------------------------------- ridge
class LinearPolicy(Policy):
    kind = "linear"

    def __init__(self, l2: float = 1e-2):
        self.l2 = l2

    def fit(self, X, Y, **_):
        self.norm = Normalizer(X)
        Z = np.c_[self.norm(X), np.ones(len(X))].astype(np.float64)
        A = Z.T @ Z + self.l2 * len(X) * np.eye(Z.shape[1])
        self.W = np.linalg.solve(A, Z.T @ Y).astype(np.float32)
        return {}

    def predict(self, X):
        Z = np.c_[self.norm(X), np.ones(len(X))]
        return Z @ self.W

    def state(self):
        return dict(kind=self.kind, l2=self.l2, norm=self.norm.state(), W=self.W)

    @classmethod
    def load(cls, s):
        p = cls(s["l2"])
        p.norm = Normalizer.load(s["norm"])
        p.W = s["W"]
        return p


# --------------------------------------------------------------------------- MLP
class MLPPolicy(Policy):
    """Small MLP trained with PyTorch (MSE), executed with NumPy."""

    kind = "mlp"

    def __init__(self, hidden=(256, 256), epochs=40, lr=1e-3, wd=1e-5, batch=512, seed=0):
        self.hidden, self.epochs, self.lr, self.wd, self.batch, self.seed = hidden, epochs, lr, wd, batch, seed

    def fit(self, X, Y, Xval=None, Yval=None, verbose=False):
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        torch.set_num_threads(8)
        self.norm = Normalizer(X)
        Xt = torch.tensor(self.norm(X), dtype=torch.float32)
        Yt = torch.tensor(Y, dtype=torch.float32)
        layers, d = [], X.shape[1]
        for h in self.hidden:
            layers += [nn.Linear(d, h), nn.GELU()]
            d = h
        layers += [nn.Linear(d, Y.shape[1])]
        net = nn.Sequential(*layers)
        steps_per_epoch = max(1, len(X) // self.batch)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=self.epochs * steps_per_epoch)
        g = torch.Generator().manual_seed(self.seed)
        hist = {"train": [], "val": []}
        t0 = time.time()
        for ep in range(self.epochs):
            perm = torch.randperm(len(X), generator=g)
            tot = 0.0
            for i in range(steps_per_epoch):
                b = perm[i * self.batch : (i + 1) * self.batch]
                loss = ((net(Xt[b]) - Yt[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item()
            hist["train"].append(tot / steps_per_epoch)
            if Xval is not None:
                with torch.no_grad():
                    pv = net(torch.tensor(self.norm(Xval), dtype=torch.float32)).numpy()
                hist["val"].append(float(((pv - Yval) ** 2).mean()))
            if verbose and (ep % 10 == 0 or ep == self.epochs - 1):
                print(f"  epoch {ep:3d} train {hist['train'][-1]:.5f} val {hist['val'][-1] if hist['val'] else float('nan'):.5f}")
        self.params = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in net if isinstance(m, nn.Linear)]
        hist["time"] = time.time() - t0
        return hist

    def predict(self, X):
        h = self.norm(X).astype(np.float32)
        for i, (W, b) in enumerate(self.params):
            h = h @ W + b
            if i < len(self.params) - 1:
                h = 0.5 * h * (1.0 + _erf(h / np.sqrt(2.0)))  # exact GELU
        return h

    def state(self):
        return dict(kind=self.kind, hidden=self.hidden, norm=self.norm.state(), params=self.params)

    @classmethod
    def load(cls, s):
        p = cls(s["hidden"])
        p.norm = Normalizer.load(s["norm"])
        p.params = s["params"]
        return p


def _erf(x):
    from scipy.special import erf

    return erf(x).astype(np.float32)


class ChunkedPolicy(Policy):
    """Action chunking with temporal ensembling (Zhao et al., 2023, ACT), on top of an MLP.

    The network predicts the next H actions at every step; the executed action at time t is the
    exponentially weighted mean of all predictions made for t (weights exp(-m * i), i = 0 oldest).
    """

    kind = "chunk"

    def __init__(self, base: MLPPolicy, horizon: int, m: float = 0.1):
        self.base, self.H, self.m = base, horizon, m
        self.reset()

    def reset(self):
        self.t = 0
        self.preds: list[tuple[int, np.ndarray]] = []

    def predict(self, X):
        return self.base.predict(X)[:, :4]  # first action of each chunk (offline metrics)

    def __call__(self, x):
        chunk = np.clip(self.base.predict(x[None])[0].reshape(self.H, 4), -1, 1)
        self.preds.append((self.t, chunk))
        self.preds = [(t0, c) for t0, c in self.preds if self.t - t0 < self.H]
        acts = np.array([c[self.t - t0] for t0, c in self.preds])  # oldest first
        w = np.exp(-self.m * np.arange(len(acts)))
        self.t += 1
        return (w[:, None] * acts).sum(0) / w.sum()

    def state(self):
        return dict(kind=self.kind, base=self.base.state(), H=self.H, m=self.m)

    @classmethod
    def load(cls, s):
        return cls(MLPPolicy.load(s["base"]), s["H"], s["m"])


POLICIES = {"knn": KNNPolicy, "linear": LinearPolicy, "mlp": MLPPolicy, "chunk": ChunkedPolicy}


def load_policy(state: dict) -> Policy:
    if state["kind"] == "gauss" and "gauss" not in POLICIES:
        import imitation_learning.learning.ppo  # noqa: F401  (registers GaussianPolicy)
    return POLICIES[state["kind"]].load(state)


def make_policy(kind: str, seed: int = 0, **kw) -> Policy:
    if kind == "mlp":
        return MLPPolicy(seed=seed, **kw)
    if kind == "knn":
        return KNNPolicy(seed=seed, **kw)
    return LinearPolicy(**kw)
