"""Network generators for rumor spreading simulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

NetworkKind = Literal["random", "small_world", "scale_free"]


@dataclass(frozen=True)
class NetworkConfig:
    kind: NetworkKind
    n_agents: int
    random_edge_probability: float = 0.04
    small_world_k: int = 4
    small_world_rewire_probability: float = 0.1
    scale_free_edges_per_node: int = 2
    seed: int = 42


@dataclass(frozen=True)
class Network:
    adjacency: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int], ...]
    positions: tuple[tuple[float, float], ...]


def generate_network(config: NetworkConfig) -> Network:
    _validate_config(config)
    rng = np.random.default_rng(config.seed)

    if config.kind == "random":
        edges = _random_edges(config.n_agents, config.random_edge_probability, rng)
    elif config.kind == "small_world":
        edges = _small_world_edges(
            config.n_agents,
            config.small_world_k,
            config.small_world_rewire_probability,
            rng,
        )
    elif config.kind == "scale_free":
        edges = _scale_free_edges(config.n_agents, config.scale_free_edges_per_node, rng)
    else:
        raise ValueError(f"Unsupported network kind: {config.kind}")

    adjacency = _build_adjacency(config.n_agents, edges)
    positions = _circular_positions(config.n_agents)
    return Network(adjacency=adjacency, edges=tuple(sorted(edges)), positions=positions)


def _validate_config(config: NetworkConfig) -> None:
    if not 2 <= config.n_agents <= 300:
        raise ValueError("n_agents must be between 2 and 300.")
    if not 0 <= config.random_edge_probability <= 1:
        raise ValueError("random_edge_probability must be between 0 and 1.")
    if not 0 <= config.small_world_rewire_probability <= 1:
        raise ValueError("small_world_rewire_probability must be between 0 and 1.")
    if config.small_world_k < 2:
        raise ValueError("small_world_k must be at least 2.")
    if config.small_world_k >= config.n_agents:
        raise ValueError("small_world_k must be smaller than n_agents.")
    if config.small_world_k % 2 != 0:
        raise ValueError("small_world_k must be even.")
    if config.scale_free_edges_per_node < 1:
        raise ValueError("scale_free_edges_per_node must be at least 1.")
    if config.scale_free_edges_per_node >= config.n_agents:
        raise ValueError("scale_free_edges_per_node must be smaller than n_agents.")


def _normal_edge(a: int, b: int) -> tuple[int, int]:
    if a == b:
        raise ValueError("Self-loops are not supported.")
    return (a, b) if a < b else (b, a)


def _random_edges(n_agents: int, probability: float, rng: np.random.Generator) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for i in range(n_agents):
        for j in range(i + 1, n_agents):
            if rng.random() < probability:
                edges.add((i, j))
    return _ensure_connected(n_agents, edges, rng)


def _small_world_edges(
    n_agents: int,
    k_neighbors: int,
    rewire_probability: float,
    rng: np.random.Generator,
) -> set[tuple[int, int]]:
    half_k = k_neighbors // 2
    edges: set[tuple[int, int]] = set()

    for node in range(n_agents):
        for offset in range(1, half_k + 1):
            edges.add(_normal_edge(node, (node + offset) % n_agents))

    rewired_edges: set[tuple[int, int]] = set()
    for edge in edges:
        a, b = edge
        if rng.random() >= rewire_probability:
            rewired_edges.add(edge)
            continue

        candidates = [
            candidate
            for candidate in range(n_agents)
            if candidate != a and _normal_edge(a, candidate) not in rewired_edges
        ]
        if not candidates:
            rewired_edges.add(edge)
            continue
        rewired_edges.add(_normal_edge(a, int(rng.choice(candidates))))

    return _ensure_connected(n_agents, rewired_edges, rng)


def _scale_free_edges(n_agents: int, edges_per_node: int, rng: np.random.Generator) -> set[tuple[int, int]]:
    initial_nodes = min(n_agents, edges_per_node + 1)
    edges: set[tuple[int, int]] = set()
    degrees = np.zeros(n_agents, dtype=float)

    for i in range(initial_nodes):
        for j in range(i + 1, initial_nodes):
            edges.add((i, j))
            degrees[i] += 1
            degrees[j] += 1

    for new_node in range(initial_nodes, n_agents):
        existing_nodes = np.arange(new_node)
        weights = degrees[:new_node] + 1.0
        probabilities = weights / weights.sum()
        target_count = min(edges_per_node, new_node)
        targets = rng.choice(existing_nodes, size=target_count, replace=False, p=probabilities)

        for target in targets:
            edge = _normal_edge(new_node, int(target))
            edges.add(edge)
            degrees[new_node] += 1
            degrees[int(target)] += 1

    return _ensure_connected(n_agents, edges, rng)


def _ensure_connected(
    n_agents: int,
    edges: set[tuple[int, int]],
    rng: np.random.Generator,
) -> set[tuple[int, int]]:
    if n_agents <= 1:
        return edges

    adjacency = [set() for _ in range(n_agents)]
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)

    visited = set()
    components: list[list[int]] = []
    for start in range(n_agents):
        if start in visited:
            continue
        stack = [start]
        component = []
        visited.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in adjacency[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    stack.append(neighbor)
        components.append(component)

    for left, right in zip(components, components[1:]):
        a = int(rng.choice(left))
        b = int(rng.choice(right))
        edges.add(_normal_edge(a, b))

    return edges


def _build_adjacency(n_agents: int, edges: set[tuple[int, int]]) -> tuple[tuple[int, ...], ...]:
    adjacency = [set() for _ in range(n_agents)]
    for a, b in edges:
        adjacency[a].add(b)
        adjacency[b].add(a)
    return tuple(tuple(sorted(neighbors)) for neighbors in adjacency)


def _circular_positions(n_agents: int) -> tuple[tuple[float, float], ...]:
    angles = np.linspace(0, 2 * np.pi, n_agents, endpoint=False)
    return tuple((float(np.cos(angle)), float(np.sin(angle))) for angle in angles)
