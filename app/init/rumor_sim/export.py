"""Export helpers for simulation results."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from rumor_sim.plot_config import configure_matplotlib_cache

configure_matplotlib_cache()

import matplotlib.pyplot as plt

from rumor_sim.metrics import SimulationMetrics
from rumor_sim.model import SimulationResult
from rumor_sim.network import NetworkConfig


def export_history_csv(result: SimulationResult, path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.history.to_csv(output_path, index=False, encoding="utf-8")
    return output_path


def export_metadata_json(
    result: SimulationResult,
    network_config: NetworkConfig,
    metrics: SimulationMetrics,
    path: str | Path,
) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "simulation_config": asdict(result.config),
        "network_config": asdict(network_config),
        "metrics": metrics.to_dict(),
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def export_history_png(result: SimulationResult, path: str | Path) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(result.history["step"], result.history["susceptible"], label="S: Unknown", color="#4776b4")
    ax.plot(result.history["step"], result.history["spreading"], label="I: Spreading", color="#d14c45")
    ax.plot(result.history["step"], result.history["stopped"], label="R: Stopped", color="#4f9853")
    ax.set_xlabel("Step")
    ax.set_ylabel("Agents")
    ax.set_title("Rumor spreading over time")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
