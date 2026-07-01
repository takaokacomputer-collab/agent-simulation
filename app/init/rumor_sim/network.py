"""Small-world network generator with intimacy weights."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class NetworkConfig:
    n_agents: int
    average_intimacy: float = 0.5
    intimacy_variability: float = 0.2
    seed: int = 42


@dataclass(frozen=True)
class Network:
    adjacency: tuple[tuple[int, ...], ...]
    edges: tuple[tuple[int, int], ...]
    positions: tuple[tuple[float, float], ...]
    intimacy_weights: tuple[tuple[float, ...], ...]


def generate_network(config: NetworkConfig) -> Network:
    _validate_config(config)
    rng = np.random.default_rng(config.seed)

    edges = _small_world_edges(config.n_agents, rng)
    adjacency = _build_adjacency(config.n_agents, edges)
    intimacy_weights = _build_intimacy_weights(
        adjacency,
        config.average_intimacy,
        config.intimacy_variability,
        rng,
    )
    positions = _circular_positions(config.n_agents)

    return Network(
        adjacency=adjacency,
        edges=tuple(sorted(edges)),
        positions=positions,
        intimacy_weights=intimacy_weights,
    )


def _validate_config(config: NetworkConfig) -> None:
    if not 2 <= config.n_agents <= 1000:
        raise ValueError("n_agents must be between 2 and 1000.")
    if not 0 <= config.average_intimacy <= 1:
        raise ValueError("average_intimacy must be between 0 and 1.")
    if not 0 <= config.intimacy_variability <= 0.5:
        raise ValueError("intimacy_variability must be between 0 and 0.5.")


def _normal_edge(a: int, b: int) -> tuple[int, int]:
    if a == b:
        raise ValueError("Self-loops are not supported.")
    return (a, b) if a < b else (b, a)


def _small_world_edges(n_agents: int, rng: np.random.Generator) -> set[tuple[int, int]]:
    k_neighbors = 4
    rewire_probability = 0.1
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


def _build_intimacy_weights(
    adjacency: tuple[tuple[int, ...], ...],
    average_intimacy: float,
    intimacy_variability: float,
    rng: np.random.Generator,
) -> tuple[tuple[float, ...], ...]:
    if average_intimacy == 0.0 and intimacy_variability == 0.0:
        weight_map: list[dict[int, float]] = [dict() for _ in adjacency]
        for node, neighbors in enumerate(adjacency):
            for neighbor in neighbors:
                if neighbor in weight_map[node]:
                    continue
                weight_map[node][neighbor] = 0.0
                weight_map[neighbor][node] = 0.0
        return tuple(tuple(weight_map[node][neighbor] for neighbor in adjacency[node]) for node in range(len(adjacency)))

    if average_intimacy == 1.0 and intimacy_variability == 0.0:
        weight_map: list[dict[int, float]] = [dict() for _ in adjacency]
        for node, neighbors in enumerate(adjacency):
            for neighbor in neighbors:
                if neighbor in weight_map[node]:
                    continue
                weight_map[node][neighbor] = 1.0
                weight_map[neighbor][node] = 1.0
        return tuple(tuple(weight_map[node][neighbor] for neighbor in adjacency[node]) for node in range(len(adjacency)))

    lower = max(0.0, average_intimacy - intimacy_variability)
    upper = min(1.0, average_intimacy + intimacy_variability)
    weight_map: list[dict[int, float]] = [dict() for _ in adjacency]

    for node, neighbors in enumerate(adjacency):
        for neighbor in neighbors:
            if neighbor in weight_map[node]:
                continue
            weight = float(rng.uniform(lower, upper))
            weight_map[node][neighbor] = weight
            weight_map[neighbor][node] = weight

    return tuple(tuple(weight_map[node][neighbor] for neighbor in adjacency[node]) for node in range(len(adjacency)))


def _circular_positions(n_agents: int) -> tuple[tuple[float, float], ...]:
    angles = np.linspace(0, 2 * np.pi, n_agents, endpoint=False)
    return tuple((float(np.cos(angle)), float(np.sin(angle))) for angle in angles)
