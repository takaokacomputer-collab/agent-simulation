"""Summary metrics for rumor simulations."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class SimulationMetrics:
    final_reached: int
    final_reached_rate: float
    peak_spreaders: int
    peak_step: int
    duration_steps: int

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


def calculate_metrics(history: pd.DataFrame) -> SimulationMetrics:
    if history.empty:
        raise ValueError("history must not be empty.")

    peak_row = history.loc[history["spreading"].idxmax()]
    final_row = history.iloc[-1]

    return SimulationMetrics(
        final_reached=int(final_row["reached"]),
        final_reached_rate=float(final_row["reached_rate"]),
        peak_spreaders=int(peak_row["spreading"]),
        peak_step=int(peak_row["step"]),
        duration_steps=int(final_row["step"]),
    )
