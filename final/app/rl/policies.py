from __future__ import annotations

from functools import partial

from gymnasium import spaces
import numpy as np
import torch
from torch import nn
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


def is_scheduling_space(space) -> bool:
    return (isinstance(space, spaces.Dict)
            and set(space.spaces) == {"globals", "candidates", "meetings"}
            and len(space["globals"].shape) == 1
            and len(space["candidates"].shape) == 2
            and len(space["meetings"].shape) == 3
            and space["meetings"].shape[0] == space["candidates"].shape[0]
            and space["meetings"].shape[-1] == 4)


def _mlp(widths, activation):
    layers = []
    for left, right in zip(widths, widths[1:]):
        layers.extend((nn.Linear(left, right), activation()))
    return nn.Sequential(*layers)


def _masked_pool(values, presence, dim):
    """Mean and max; empty/padded sets contribute exactly zero, including bias."""
    valid = presence > 0
    mean = (values * presence).sum(dim) / presence.sum(dim).clamp_min(1)
    maximum = values.masked_fill(~valid, -torch.inf).amax(dim)
    maximum = torch.where(valid.any(dim), maximum, torch.zeros_like(maximum))
    return torch.cat((mean, maximum), dim=-1)


class SchedulingFeaturesExtractor(BaseFeaturesExtractor):
    """Shared meeting embeddings plus per-candidate scalars and global context.

    All raw day/start/end values enter a nonlinear MLP; a learned seven-day
    embedding also prevents treating neighboring days as interchangeable.
    Meeting order is immaterial; presence-masked mean/max preserve information
    from every real meeting without a dense catalog projection.
    """

    def __init__(self, observation_space):
        if not is_scheduling_space(observation_space):
            raise ValueError("Scheduling policy requires globals/candidates/meetings spaces")
        self.local_dim = observation_space["candidates"].shape[-1] + 32
        super().__init__(observation_space, features_dim=self.local_dim + 64 + 1)
        self.day_embedding = nn.Embedding(7, 4)
        self.meeting_net = _mlp([8, 16, 16], nn.Tanh)
        self.global_net = _mlp([observation_space["globals"].shape[0], 64], nn.Tanh)

    def forward(self, observations):
        candidates, meetings = observations["candidates"], observations["meetings"]
        presence = meetings[..., :1]
        days = (meetings[..., 1] * 6).round().long().clamp(0, 6)
        embedded = self.meeting_net(torch.cat((meetings, self.day_embedding(days)), dim=-1))
        pooled = _masked_pool(embedded, presence, dim=-2)
        local = torch.cat((candidates, pooled), dim=-1) * candidates[..., :1]
        batch, capacity, _ = local.shape
        # STOP has its own marker and always occupies the final, fixed slot.
        local = torch.cat((local, local.new_zeros(batch, 1, self.local_dim)), dim=1)
        context = self.global_net(observations["globals"]).unsqueeze(1)
        stop = local.new_zeros(batch, capacity + 1, 1)
        stop[:, -1] = 1
        return torch.cat((local, context.expand(-1, capacity + 1, -1), stop), dim=-1)


class SchedulingMlpExtractor(nn.Module):
    def __init__(self, features_dim, local_dim, net_arch, activation_fn):
        super().__init__()
        actor = net_arch.get("pi", []) if isinstance(net_arch, dict) else net_arch
        critic = net_arch.get("vf", []) if isinstance(net_arch, dict) else net_arch
        self.local_dim = local_dim
        self.policy_net = _mlp([features_dim, *actor], activation_fn)
        self.value_net = _mlp([64 + 2 * local_dim, *critic], activation_fn)
        self.latent_dim_pi = actor[-1] if actor else features_dim
        self.latent_dim_vf = critic[-1] if critic else 64 + 2 * local_dim

    def forward_actor(self, features):
        return self.policy_net(features)

    def forward_critic(self, features):
        local = features[:, :-1, :self.local_dim]
        if local.shape[1]:
            pooled = _masked_pool(local, local[..., :1], dim=1)
        else:
            pooled = features.new_zeros(features.shape[0], 2 * self.local_dim)
        context = features[:, -1, self.local_dim:self.local_dim + 64]
        return self.value_net(torch.cat((context, pooled), dim=-1))

    def forward(self, features):
        return self.forward_actor(features), self.forward_critic(features)


class SharedActionHead(nn.Linear):
    def __init__(self, latent_dim):
        super().__init__(latent_dim, 1)

    def forward(self, latent):
        return super().forward(latent).squeeze(-1)


class CompactSchedulingPolicy(MaskableActorCriticPolicy):
    """Shared 64x64 candidate scorer, contextual STOP, and separate value head.

    Parameter count depends on feature widths, never on candidate capacity or
    max_meetings. Inherited SB3 methods consume [batch, capacity+1] logits.
    """

    def __init__(self, *args, **kwargs):
        kwargs["features_extractor_class"] = SchedulingFeaturesExtractor
        kwargs["share_features_extractor"] = True
        super().__init__(*args, **kwargs)
        if not isinstance(self.action_space, spaces.Discrete) or (
                self.action_space.n != self.observation_space["candidates"].shape[0] + 1):
            raise ValueError("Scheduling actions must align with candidate slots plus STOP")

    def _build_mlp_extractor(self):
        self.mlp_extractor = SchedulingMlpExtractor(
            self.features_dim, self.features_extractor.local_dim, self.net_arch, self.activation_fn)

    def _get_action_dist_from_latent(self, latent_pi):
        # With thousands of actions, 2.7.1's masked categorical can fail its
        # simplex tolerance in float32. Normalize only the small logits vector
        # in float64; observations, embeddings and learned weights stay float32.
        return self.action_dist.proba_distribution(action_logits=self.action_net(latent_pi).double())

    def _build(self, lr_schedule):
        # Same lifecycle as official _build, substituting only the structured
        # extractor and shared scalar head (never allocate the default N-head).
        self._build_mlp_extractor()
        self.action_net = SharedActionHead(self.mlp_extractor.latent_dim_pi)
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            for module, gain in ((self.features_extractor, np.sqrt(2)),
                                 (self.mlp_extractor, np.sqrt(2)),
                                 (self.action_net, .01), (self.value_net, 1)):
                module.apply(partial(self.init_weights, gain=gain))
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                              **self.optimizer_kwargs)
