from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import shutil
from typing import Sequence

import numpy as np
import torch

from .agent import AgentConfig, EnvelopeDDPG, Transition
from .metrics import CompressionMetrics, Constraints
from .probe import CompressionProbe
from .search_space import LayerwiseSearchSpace


@dataclass
class SearchConfig:
    episodes: int = 1500
    updates_per_episode: int = 1
    seed: int = 42
    preference: tuple[float, float, float, float] = (0.55, 0.15, 0.15, 0.15)


class MCMCSearch:
    def __init__(
        self,
        space: LayerwiseSearchSpace,
        probe: CompressionProbe,
        baseline: CompressionMetrics,
        constraints: Constraints,
        output_dir: str | Path,
        search_config: SearchConfig | None = None,
        agent_config: AgentConfig | None = None,
        device: str = "cpu",
    ):
        self.space = space
        self.probe = probe
        self.baseline = baseline
        self.constraints = constraints
        self.config = search_config or SearchConfig()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        random.seed(self.config.seed)
        np.random.seed(self.config.seed)
        torch.manual_seed(self.config.seed)
        self.agent = EnvelopeDDPG(agent_config or AgentConfig(), self.config.preference, device)
        self.records: list[dict[str, object]] = []

    def _score(self, metrics: CompressionMetrics) -> float:
        preference = np.asarray(self.config.preference, dtype=np.float32)
        preference /= preference.sum()
        utility = float(preference @ metrics.reward_vector(self.baseline))
        violations = sum(self.constraints.violations(metrics).values())
        return utility if violations == 0 else -1e3 - violations

    def _write_record(self, record: dict[str, object]) -> None:
        with (self.output_dir / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def run(self) -> dict[str, object]:
        if (self.output_dir / "history.jsonl").exists():
            raise FileExistsError("output directory already contains history.jsonl")
        zero_strategy = self.space.strategy([0.0] * len(self.space.layers))
        metadata = {
            "search": asdict(self.config),
            "agent": asdict(self.agent.config),
            "constraints": asdict(self.constraints),
            "baseline": self.baseline.as_dict(),
            "reward_order": ["map_50_95", "negative_flops_ratio", "negative_latency_ratio", "negative_memory_ratio"],
            "zero_strategy": zero_strategy,
        }
        (self.output_dir / "config.resolved.json").write_text(json.dumps(metadata, indent=2) + "\n")
        best: dict[str, object] | None = None
        for episode in range(self.config.episodes):
            actions: list[float] = []
            states: list[np.ndarray] = []
            reduced = 0.0
            previous = 0.0
            for index, layer in enumerate(self.space.layers):
                state = self.space.state(index, reduced, previous)
                raw = self.agent.act(state, episode, explore=True) * layer.max_prune_ratio
                snapped, _ = layer.snap_action(raw)
                states.append(state)
                actions.append(snapped)
                reduced += self.space.estimated_reduced_flops(index, snapped)
                previous = snapped
            strategy = self.space.strategy(actions)
            metrics = self.probe.evaluate(strategy, episode)
            terminal_reward = metrics.reward_vector(self.baseline)
            zero_reward = np.zeros_like(terminal_reward)
            for index, (state, action) in enumerate(zip(states, actions)):
                terminal = index == len(states) - 1
                next_state = np.zeros_like(state) if terminal else states[index + 1]
                self.agent.remember(
                    Transition(state, action, terminal_reward if terminal else zero_reward, next_state, terminal)
                )
            fraction = episode / max(self.config.episodes - 1, 1)
            losses = None
            for _ in range(self.config.updates_per_episode):
                losses = self.agent.update(homotopy_lambda=0.01 + 0.99 * fraction) or losses
            record = {
                "episode": episode,
                "strategy": strategy,
                "metrics": metrics.as_dict(),
                "reward": terminal_reward.tolist(),
                "feasible": self.constraints.feasible(metrics),
                "violations": self.constraints.violations(metrics),
                "selection_score": self._score(metrics),
                "losses": losses,
            }
            self.records.append(record)
            self._write_record(record)
            if best is None or float(record["selection_score"]) > float(best["selection_score"]):
                best = record
                (self.output_dir / "best_strategy.json").write_text(
                    json.dumps(best, ensure_ascii=False, indent=2) + "\n"
                )
        assert best is not None
        checkpoint_path = best["metrics"].get("checkpoint_path")
        if checkpoint_path:
            final_checkpoint = self.output_dir / "best_model.pt"
            shutil.copy2(checkpoint_path, final_checkpoint)
            best["metrics"]["checkpoint_path"] = str(final_checkpoint.resolve())
            (self.output_dir / "best_strategy.json").write_text(
                json.dumps(best, ensure_ascii=False, indent=2) + "\n"
            )
        torch.save(
            {"actor": self.agent.actor.state_dict(), "critic": self.agent.critic.state_dict(), "metadata": metadata},
            self.output_dir / "agent.pt",
        )
        return best
