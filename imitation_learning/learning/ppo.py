"""PPO (Schulman et al., 2017) for the same follow task, observation and action space.

* Actor: the same MLP as the imitation policy (60 -> 256 -> 256 -> 4, GELU) + state-independent
  log-std -> can be trained from scratch or initialised from a BC/DART policy (fine-tuning).
* Critic: separate MLP of the same size.
* Rollouts run in the existing process pool (rendered camera + detector, exactly as at test time);
  the workers only sample actions, log-probs/values/advantages are recomputed here.
* Reward (privileged, simulation only), per 50 ms step:
      r = 1 - 0.5 * ||p - p_des|| - 0.5 * centering - 0.1 * ||a_t - a_{t-1}||^2,   -20 on failure
  Time-limit truncation at 30 s is bootstrapped with V (not treated as terminal).
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from imitation_learning.learning.features import ObsConfig, stack_history
from imitation_learning.learning.policies import MLPPolicy, Normalizer, Policy
from imitation_learning.rollout import specs_for


# --------------------------------------------------------------------------- worker-side policy
class GaussianPolicy(Policy):
    """Stochastic actor executed inside rollout workers (NumPy)."""

    kind = "gauss"

    def __init__(self, mean: MLPPolicy, log_std: np.ndarray):
        self.mean, self.log_std = mean, log_std
        self.rng = np.random.default_rng()

    def predict(self, X):
        return self.mean.predict(X)

    def __call__(self, x):
        mu = self.mean.predict(x[None])[0]
        return (mu + np.exp(self.log_std) * self.rng.standard_normal(4)).astype(np.float32)  # env clips

    def state(self):
        return dict(kind=self.kind, mean=self.mean.state(), log_std=self.log_std)

    @classmethod
    def load(cls, s):
        return cls(MLPPolicy.load(s["mean"]), s["log_std"])


def _register():
    from imitation_learning.learning import policies

    policies.POLICIES["gauss"] = GaussianPolicy


_register()


# --------------------------------------------------------------------------- torch modules
def mlp(d_in, d_out, hidden=(256, 256)):
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.GELU()]
        d = h
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def actor_from_mlp(p: MLPPolicy) -> nn.Sequential:
    net = mlp(p.params[0][0].shape[0], 4)
    lin = [m for m in net if isinstance(m, nn.Linear)]
    with torch.no_grad():
        for m, (W, b) in zip(lin, p.params):
            m.weight.copy_(torch.tensor(W.T))
            m.bias.copy_(torch.tensor(b))
    return net


def mlp_from_actor(net: nn.Sequential, norm: Normalizer) -> MLPPolicy:
    p = MLPPolicy()
    p.norm = norm
    p.params = [(m.weight.detach().numpy().T.copy(), m.bias.detach().numpy().copy()) for m in net if isinstance(m, nn.Linear)]
    return p


# --------------------------------------------------------------------------- reward
def rewards(ep: dict) -> tuple[np.ndarray, bool]:
    I = ep["info"]
    seen, cerr, perr = I[:, 0], np.nan_to_num(I[:, 3], nan=1.0), I[:, 4]
    a = np.clip(ep["action"], -1, 1)
    da = np.r_[np.zeros((1, 4)), np.diff(a, axis=0)]
    r = 1.0 - 0.5 * perr - 0.5 * np.where(seen > 0.5, cerr, 1.0) - 0.1 * (da**2).sum(1)
    terminal = not ep["success"]
    if terminal:
        r[-1] -= 20.0
    return r.astype(np.float32), terminal


@dataclass
class PPOConfig:
    total_steps: int = 6_000_000
    steps_per_iter: int = 24_000
    epochs: int = 8
    minibatch: int = 4096
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    lr_actor: float = 3e-4
    lr_critic: float = 1e-3
    log_std0: float = -1.0
    critic_warmup_iters: int = 0  # fine-tuning: fit the critic first, actor frozen
    max_grad: float = 0.5
    seed: int = 0


def train_ppo(runner, scen_fn, cfg: PPOConfig, obs: ObsConfig, norm: Normalizer, init: MLPPolicy | None = None, eval_fn=None, eval_every=5, log=print):
    torch.manual_seed(cfg.seed)
    actor = actor_from_mlp(init) if init is not None else mlp(obs.dim, 4)
    if init is None:  # small initial outputs -> start near hover
        with torch.no_grad():
            actor[-1].weight.mul_(0.01)
            actor[-1].bias.zero_()
    log_std = nn.Parameter(torch.full((4,), cfg.log_std0))
    critic = mlp(obs.dim, 1)
    opt_a = torch.optim.Adam(list(actor.parameters()) + [log_std], lr=cfg.lr_actor)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg.lr_critic)
    mu_t, sd_t = torch.tensor(norm.mu), torch.tensor(norm.sd)
    history, steps, it = [], 0, 0
    t0 = time.time()
    while steps < cfg.total_steps:
        mean_pol = mlp_from_actor(actor, norm)
        st = GaussianPolicy(mean_pol, log_std.detach().numpy().copy()).state()
        # ---- collect
        eps, n = [], 0
        while n < cfg.steps_per_iter:
            batch = runner.run(specs_for(scen_fn(it, len(eps), runner.n * 2), obs, seed=it), st, chunk=1)
            eps += batch
            n += sum(len(e["raw"]) for e in batch)
        steps += n
        X, A, R, D, ep_ret, ep_len, succ = [], [], [], [], [], [], []
        for e in eps:
            x = stack_history(e["raw"], obs)
            r, term = rewards(e)
            X.append(x)
            A.append(e["action"])
            R.append(r)
            D.append(term)
            ep_ret.append(r.sum())
            ep_len.append(len(r))
            succ.append(e["success"])
        Xt = (torch.tensor(np.concatenate(X)) - mu_t) / sd_t
        At = torch.tensor(np.concatenate(A))
        with torch.no_grad():
            V = critic(Xt).squeeze(-1).numpy()
            dist = torch.distributions.Normal(actor(Xt), log_std.exp())
            old_logp = dist.log_prob(At).sum(-1)
        # ---- GAE per episode (bootstrap at time-limit truncation)
        adv = np.zeros(len(V), np.float32)
        k = 0
        for r, term in zip(R, D):
            T = len(r)
            v = V[k : k + T]
            v_next = np.r_[v[1:], 0.0 if term else v[-1]]
            delta = r + cfg.gamma * v_next - v
            g = 0.0
            for t in range(T - 1, -1, -1):
                g = delta[t] + cfg.gamma * cfg.lam * g
                adv[k + t] = g
            k += T
        ret = torch.tensor(adv + V)
        advt = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-8))
        # ---- update
        N = len(Xt)
        train_actor = it >= cfg.critic_warmup_iters
        for _ in range(cfg.epochs):
            perm = torch.randperm(N)
            for i in range(0, N, cfg.minibatch):
                b = perm[i : i + cfg.minibatch]
                vl = ((critic(Xt[b]).squeeze(-1) - ret[b]) ** 2).mean()
                opt_c.zero_grad()
                vl.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg.max_grad)
                opt_c.step()
                if train_actor:
                    dist = torch.distributions.Normal(actor(Xt[b]), log_std.exp())
                    ratio = (dist.log_prob(At[b]).sum(-1) - old_logp[b]).exp()
                    pl = -torch.min(ratio * advt[b], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * advt[b]).mean()
                    opt_a.zero_grad()
                    pl.backward()
                    nn.utils.clip_grad_norm_(list(actor.parameters()) + [log_std], cfg.max_grad)
                    opt_a.step()
        rec = dict(
            iter=it,
            steps=steps,
            ep_return=float(np.mean(ep_ret)),
            ep_len=float(np.mean(ep_len)),
            train_success=float(np.mean(succ)),
            std=float(log_std.detach().exp().mean()),
            wall=time.time() - t0,
        )
        if eval_fn is not None and (it % eval_every == 0 or steps >= cfg.total_steps):
            rec.update(eval_fn(mlp_from_actor(actor, norm).state()))
        history.append(rec)
        log(f"[ppo] it {it} steps {steps / 1e6:.2f}M ret {rec['ep_return']:.1f} len {rec['ep_len']:.0f} succ {rec['train_success']:.2f} std {rec['std']:.3f}" + (f" | eval {rec.get('id_success', float('nan')):.2f}/{rec.get('ood_success', float('nan')):.2f}" if "id_success" in rec else ""))
        it += 1
    return mlp_from_actor(actor, norm), history
