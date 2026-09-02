from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from MCMC.agent import AgentConfig
from MCMC.metrics import CompressionMetrics, Constraints
from MCMC.probe import CommandProbe, SyntheticProbe
from MCMC.search import MCMCSearch, SearchConfig
from MCMC.search_space import LayerwiseSearchSpace


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the single-board MCMC compression baseline")
    parser.add_argument("--config", type=Path, default=Path("MCMC/configs/single_board.yaml"))
    parser.add_argument("--synthetic-smoke", action="store_true", help="use fake metrics; never a formal result")
    parser.add_argument("--episodes", type=int, help="override search length")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    baseline = CompressionMetrics.from_mapping(cfg["baseline"])
    space = LayerwiseSearchSpace.from_json(cfg["layers"])
    search_cfg = SearchConfig(**cfg.get("search", {}))
    if args.episodes is not None:
        search_cfg.episodes = args.episodes
    agent_cfg = AgentConfig(**cfg.get("agent", {}))
    constraints = Constraints(**cfg.get("constraints", {}))
    if args.synthetic_smoke:
        probe = SyntheticProbe(baseline)
    else:
        command = cfg.get("probe", {}).get("command")
        if not command:
            parser.error("set probe.command in the config or use --synthetic-smoke")
        probe = CommandProbe(command, cfg["probe"].get("work_dir", "MCMC/outputs/probes"))
    search = MCMCSearch(
        space, probe, baseline, constraints, cfg.get("output_dir", "MCMC/outputs/search"),
        search_cfg, agent_cfg, cfg.get("device", "cpu"),
    )
    print(json.dumps(search.run(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
