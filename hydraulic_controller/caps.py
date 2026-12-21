"""PPO with CAPS action smoothness (Mysore et al. 2021, "Regularizing action policies for smooth control").

The loss, not the reward, asks the actor for smooth valve commands, which keeps valve travel low on the real
machine. Standing still does not satisfy it any better than moving smoothly, so it does not stall tracking.

- temporal: ||pi(s_t) - pi(s_t+1)||^2 on consecutive rollout states of the same episode
- spatial: ||pi(s) - pi(s + n)||^2, n ~ N(0, sigma^2) in the normalized observation space; limits how hard the
  policy reacts to small state changes (a loop-gain limit)

The term uses the auxiliary-loss slot PPO.update() has for symmetry and is logged as "symmetry".
"""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO


class _CapsTerm:
    use_mirror_loss = True
    mirror_loss_coeff = 1.0

    def __init__(self, alg, temporal: float, spatial: float, sigma: float, samples: int = 8192):
        self.alg, self.temporal, self.spatial, self.sigma, self.samples = (
            alg,
            temporal,
            spatial,
            sigma,
            samples,
        )

    def augment_batch(self, batch, original_batch_size):
        pass

    def compute_loss(self, actor, batch, original_batch_size):
        st = self.alg.storage
        T, N = st.dones.shape[:2]
        t = torch.randint(0, T - 1, (self.samples,), device=st.dones.device)
        e = torch.randint(0, N, (self.samples,), device=st.dones.device)
        z0 = actor.get_latent(st.observations[t, e])  # normalized policy input
        z1 = actor.get_latent(st.observations[t + 1, e])
        a0 = actor.mlp(z0)  # Gaussian mean = deterministic action
        same = 1.0 - st.dones[t, e].float().flatten()  # s_t+1 belongs to the same episode
        temporal = ((actor.mlp(z1) - a0).square().sum(-1) * same).sum() / same.sum().clamp_min(1.0)
        spatial = (actor.mlp(z0 + self.sigma * torch.randn_like(z0)) - a0).square().sum(-1).mean()
        return self.temporal * temporal + self.spatial * spatial


class CapsPPO(PPO):
    def __init__(self, *args, caps_temporal=0.5, caps_spatial=2.5, caps_sigma=0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.symmetry = _CapsTerm(self, caps_temporal, caps_spatial, caps_sigma)
