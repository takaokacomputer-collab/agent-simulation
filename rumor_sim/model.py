"""SIR-style rumor spreading model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from rumor_sim.network import Network

AgentState = Literal["S", "I", "R"]

SUSCEPTIBLE = 0
SPREADING = 1
STOPPED = 2


@dataclass(frozen=True)
class SimulationConfig:
    n_agents: int
    initial_spreaders: int
    infection_probability: float
    stop_probability: float
    max_steps: int
    seed: int = 42


@dataclass(frozen=True)
class SimulationResult:
    config: SimulationConfig
    network: Network
    history: pd.DataFrame
    states_by_step: tuple[tuple[int, ...], ...]


def run_simulation(config: SimulationConfig, network: Network) -> SimulationResult:
    _validate_config(config, len(network.adjacency))
    rng = np.random.default_rng(config.seed)

    states = np.full(config.n_agents, SUSCEPTIBLE, dtype=np.int8)
    initial = rng.choice(config.n_agents, size=config.initial_spreaders, replace=False)
    states[initial] = SPREADING

    history_rows = [_summarize_step(0, states)]
    states_by_step = [tuple(int(value) for value in states)]

    for step in range(1, config.max_steps + 1):
        next_states = states.copy()
        spreading_nodes = np.flatnonzero(states == SPREADING)

        for node in spreading_nodes:
            for neighbor in network.adjacency[int(node)]:
                if states[neighbor] == SUSCEPTIBLE and rng.random() < config.infection_probability:
                    next_states[neighbor] = SPREADING

        for node in spreading_nodes:
            if rng.random() < config.stop_probability:
                next_states[int(node)] = STOPPED

        states = next_states
        history_rows.append(_summarize_step(step, states))
        states_by_step.append(tuple(int(value) for value in states))

        if not np.any(states == SPREADING):
            break

    return SimulationResult(
        config=config,
        network=network,
        history=pd.DataFrame(history_rows),
        states_by_step=tuple(states_by_step),
    )


def state_label(state: int) -> AgentState:
    if state == SUSCEPTIBLE:
        return "S"
    if state == SPREADING:
        return "I"
    if state == STOPPED:
        return "R"
    raise ValueError(f"Unknown state: {state}")


def _validate_config(config: SimulationConfig, network_size: int) -> None:
    if config.n_agents != network_size:
        raise ValueError("Simulation n_agents must match the network size.")
    if not 1 <= config.initial_spreaders <= config.n_agents:
        raise ValueError("initial_spreaders must be between 1 and n_agents.")
    if not 0 <= config.infection_probability <= 1:
        raise ValueError("infection_probability must be between 0 and 1.")
    if not 0 <= config.stop_probability <= 1:
        raise ValueError("stop_probability must be between 0 and 1.")
    if config.max_steps < 1:
        raise ValueError("max_steps must be at least 1.")


def _summarize_step(step: int, states: np.ndarray) -> dict[str, int | float]:
    susceptible = int(np.sum(states == SUSCEPTIBLE))
    spreading = int(np.sum(states == SPREADING))
    stopped = int(np.sum(states == STOPPED))
    total = int(states.size)
    reached = spreading + stopped

    return {
        "step": step,
        "susceptible": susceptible,
        "spreading": spreading,
        "stopped": stopped,
        "reached": reached,
        "reached_rate": reached / total if total else 0.0,
    }
