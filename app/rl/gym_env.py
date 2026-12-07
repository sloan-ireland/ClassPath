from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
from numbers import Integral
from typing import Callable, Mapping, Sequence

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from app.planning import PlanningInput, Schedule
from .encoders import ObservationEncoder, SchedulingEncoder
from .environment import SchedulingEnv
from .rewards import normalize_preference_weights


RewardHook = Callable[[SchedulingEnv, int, float, dict], float]


class CapacityExceededError(ValueError):
    """The complete candidate set cannot fit; choose a larger explicit capacity."""


def measure_candidate_counts(
    catalogs: Mapping[str, Mapping[str, dict]], requests: Sequence[PlanningInput],
) -> tuple[int, ...]:
    """Exact requested combination counts, before legality masks, excluding STOP."""
    return tuple(SchedulingEnv(catalogs[r.term], r).stop_action for r in requests)


class SchedulingGymEnv(gym.Env):
    """Sample a request per reset with an explicit padded candidate capacity.

    ``encoder`` implements observation_space(capacity) and
    encode(core_env, core_observation, capacity). ``reward_hook`` receives
    (core_env, padded_action_index, legacy_reward, info) after each transition.
    Its return replaces the reward; without a hook the core terminal reward
    is preserved exactly. Neither certifies
    academic validity. Encoder and reward-hook instances live for this adapter's
    lifetime; request cores are cached and reset in place, never rebuilt during
    reset. Hooks should be stateless and deterministic for seeded reproduction;
    reset does not reset arbitrary hook-owned state.
    """

    metadata = {"render_modes": []}

    def __init__(
        self, catalogs: Mapping[str, Mapping[str, dict]], requests: Sequence[PlanningInput],
        *, capacity: int, encoder: ObservationEncoder | None = None,
        reward_hook: RewardHook | None = None,
        preference_weights: dict | None = None,
    ):
        super().__init__()
        if isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity < 0:
            raise ValueError("capacity must be an explicit nonnegative integer")
        self.capacity = int(capacity)
        self.stop_action = self.capacity
        self.requests = tuple(deepcopy(tuple(requests)))
        if not self.requests:
            raise ValueError("At least one request is required")
        # Build once, fail before training if ANY request would overflow.
        self.preference_weights = normalize_preference_weights(preference_weights)
        self._envs = tuple(SchedulingEnv(catalogs[r.term], r,
                          preference_weights=self.preference_weights) for r in self.requests)
        self.candidate_counts = tuple(env.stop_action for env in self._envs)
        for index, count in enumerate(self.candidate_counts):
            if count > self.capacity:
                raise CapacityExceededError(
                    f"Request {index} ({self.requests[index].term}) has {count} candidate "
                    f"combinations; capacity={self.capacity}. No combinations were discarded."
                )
        self.encoder = encoder if encoder is not None else SchedulingEncoder()
        self.reward_hook = reward_hook
        self.action_space = spaces.Discrete(self.capacity + 1)
        self.observation_space = self.encoder.observation_space(self.capacity)
        self.request_index = 0
        self.env = self._envs[0]
        self._done = False
        self._score = 0.0

    @property
    def request(self) -> PlanningInput:
        return self.env.request

    def _info(self, info: dict) -> dict:
        # Translate ALL index-bearing metadata; a padded slot never aliases STOP.
        result = dict(info)
        result["action_mask"] = self._padded_mask()
        result["masked_reasons"] = {
            (self.stop_action if i == self.env.stop_action else i): reasons
            for i, reasons in info["masked_reasons"].items()
        }
        result["masked_reasons"].update({
            i: ("padded candidate slot",) for i in range(self.env.stop_action, self.capacity)
        })
        result.update(request_index=self.request_index, candidate_count=self.env.stop_action,
                      capacity=self.capacity, stop_action=self.stop_action)
        return result

    def _padded_mask(self) -> np.ndarray:
        mask = np.zeros(self.capacity + 1, dtype=np.bool_)
        core = self.env.action_mask()
        mask[:self.env.stop_action] = core[:self.env.stop_action]
        mask[self.stop_action] = core[self.env.stop_action]
        return mask

    def action_masks(self) -> np.ndarray:
        if self._done:
            raise RuntimeError("Episode ended; reset before asking the policy for another action")
        mask = self._padded_mask()
        if not mask.any():
            raise RuntimeError("Active scheduling episode has no legal action")
        return mask

    def _encode(self, observation):
        encoded = self.encoder.encode(self.env, observation, self.capacity)
        if not self.observation_space.contains(encoded):
            raise ValueError("Encoder output does not match the declared observation_space")
        return encoded

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        index = (options or {}).get("request_index")
        if index is None:
            index = int(self.np_random.integers(len(self.requests)))
        if isinstance(index, bool) or not isinstance(index, Integral) or not 0 <= index < len(self.requests):
            raise ValueError("request_index must be an in-range integer")
        self.request_index = int(index)
        self.env = self._envs[self.request_index]
        # Drive the prototype RNG from the same seeded stream, including when
        # switching to a request that has not been sampled before.
        core_seed = int(self.np_random.integers(0, 2**32))
        observation, info = self.env.reset(seed=core_seed)
        self._done = False
        self._score = 0.0
        return self._encode(observation), self._info(info)

    def step(self, action):
        if self._done:
            raise RuntimeError("Episode ended; reset before stepping again")
        # SB3's predict on a single env returns a scalar ndarray.
        if isinstance(action, np.ndarray) and action.shape == ():
            action = action.item()
        core_action = -1
        if not isinstance(action, bool) and isinstance(action, Integral):
            if int(action) == self.stop_action:
                core_action = self.env.stop_action
            elif 0 <= int(action) < self.env.stop_action:
                core_action = int(action)
        observation, reward, terminated, truncated, info = self.env.step(core_action)
        # Commit episode status before extension code that may raise. A failing
        # reward hook must not leave an ended core looking active to the policy.
        self._done = terminated or truncated
        info = self._info(info)
        info["base_reward"] = reward
        if self._done:
            info["terminal_reward"] = float(reward)
        info["is_success"] = bool(terminated and not info["failed"] and info["requirements_satisfied"])
        if self.reward_hook is not None:
            reward = float(self.reward_hook(self.env, action, reward, info))
        if not math.isfinite(reward):
            raise ValueError("reward must be finite")
        # Core rejected actions intentionally do not change the schedule's score.
        if not info["invalid_action"]:
            self._score += reward
        return (self._encode(observation), float(reward),
                terminated, truncated, info)

    def schedule(self) -> Schedule:
        return replace(self.env.schedule(), score=self._score)
