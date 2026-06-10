"""Sliding-window z-score normalization per Section 3.3.1 Eq.(4)."""

from typing import Dict

import numpy as np

_NORM_KEYS = ["gpu_usage", "memory_usage", "bandwidth", "queue_length", "load_history", "pressure"]


class RunningNormalizer:
    """
    Exponential moving statistics to approximate sliding-window z-score:

        x̃ = (x - μ_x) / σ_x    (Eq.4)

    Lower momentum → longer effective window.
    """
    def __init__(self, momentum: float = 0.001):
        self._momentum = momentum
        self._mean: Dict[str, np.ndarray] = {}
        self._var: Dict[str, np.ndarray] = {}

    def update(self, state: Dict[str, np.ndarray]) -> None:
        for key in _NORM_KEYS:
            if key not in state:
                continue
            x = state[key].astype(np.float32)
            if key not in self._mean:
                self._mean[key] = np.zeros_like(x)
                self._var[key] = np.ones_like(x)
            self._mean[key] = (1 - self._momentum) * self._mean[key] + self._momentum * x
            self._var[key] = (1 - self._momentum) * self._var[key] + self._momentum * (x - self._mean[key]) ** 2

    def normalize(self, state: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        out = {}
        for key, val in state.items():
            if key in self._mean:
                out[key] = (val - self._mean[key]) / (np.sqrt(self._var[key]) + 1e-8)
            else:
                out[key] = val
        return out

    def state_dict(self) -> dict:
        return {"mean": self._mean, "var": self._var, "momentum": self._momentum}

    def load_state_dict(self, d: dict) -> None:
        self._mean = d["mean"]
        self._var = d["var"]
        self._momentum = d.get("momentum", 0.001)
