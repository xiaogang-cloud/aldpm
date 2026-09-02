"""Thin adapters providing one scheduler environment interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .simulation_env import SimulationConfig, SimulationEnv


@runtime_checkable
class EnvironmentAdapter(Protocol):
    def reset(self) -> dict: ...
    def get_state(self) -> dict: ...
    def dispatch(self, node_id: int, model_id: int, intensity: float = 1.0) -> None: ...
    def tick(self) -> tuple[dict, float, bool, dict]: ...


class SimulationAdapter:
    def __init__(self, config: SimulationConfig | None = None):
        self._env = SimulationEnv(config)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self):
        return self._env.reset()

    def get_state(self):
        return self._env.get_state()

    def dispatch(self, node_id: int, model_id: int, intensity: float = 1.0):
        return self._env.dispatch(node_id, model_id, intensity)

    def tick(self):
        return self._env.tick()
    def evaluation_summary(self, coco_output_dir: str | None = None):
        return self._env.evaluation_summary(coco_output_dir)


@dataclass
class RealEnvConfig:
    nodes: list[dict] = field(default_factory=list)
    environment: dict = field(default_factory=dict)


class RealAdapter:
    """Lazy wrapper to avoid importing SSH dependencies for simulation-only runs."""

    def __init__(self, pool, config: dict):
        from deploy.real_env import RealDeployEnv

        self._env = RealDeployEnv(pool, config)

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self):
        return self._env.reset()

    def get_state(self):
        return self._env.get_state()

    def dispatch(self, node_id: int, model_id: int, intensity: float = 1.0):
        return self._env.dispatch(node_id, model_id, intensity)

    def tick(self):
        return self._env.tick()
