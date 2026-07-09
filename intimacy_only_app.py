from __future__ import annotations

import io
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rumor_sim.metrics import calculate_metrics
from rumor_sim.model import SPREADING, STOPPED, SUSCEPTIBLE, SimulationConfig, run_simulation
from rumor_sim.network import NetworkConfig, generate_network

STATE_COLORS = {
    SUSCEPTIBLE: "#4776b4",
    SPREADING: "#d14c45",
    STOPPED: "#4f9853",
}
STATE_LABELS = {
    SUSCEPTIBLE: "S: 未認知",
    SPREADING: "I: 拡散中",
    STOPPED: "R: 停止",
}


def main() -> None:
    st.set_page_config(page_title="仲良し度だけ変更できるエージェントシミュレーション", layout="wide")
    st.title("仲良し度のみを変える噂伝播シミュレーション")

    with st.sidebar:
        st.header("実験条件")
        n_agents = st.slider("エージェント数", 10, 200, 80, step=10)
        initial_spreaders = st.slider("初期拡散者数", 1, min(10, n_agents), 3)
        average_intimacy = st.slider("仲良し度 (平均親密度)", 0.0, 1.0, 0.5, step=0.01)
        max_steps = st.slider("最大ステップ数", 10, 100, 50, step=5)
        seed = st.number_input("乱数シード", min_value=0, max_value=999999, value=42, step=1)
        st.markdown("---")
        st.write("このアプリでは、ネットワーク構造と初期条件は固定し、\n仲良し度(親密度)のみを変更できます。" )

    network_config = NetworkConfig(
        n_agents=n_agents,
        average_intimacy=average_intimacy,
        intimacy_variability=0.0,
        seed=seed,
    )
    simulation_config = SimulationConfig(
        n_agents=n_agents,
        initial_spreaders=initial_spreaders,
        max_steps=max_steps,
        seed=seed,
    )

    network = generate_network(network_config)
    result = run_simulation(simulation_config, network)
    metrics = calculate_metrics(result.history)

    cols = st.columns(4)
    cols[0].metric("最終到達率", f"{metrics.final_reached_rate:.1%}")
    cols[1].metric("最終到達人数", f"{metrics.final_reached} / {n_agents}")
    cols[2].metric("ピーク拡散者数", metrics.peak_spreaders)
    cols[3].metric("持続ステップ数", metrics.duration_steps)

    left, right = st.columns([1.2, 0.8])
    with left:
        st.subheader("S/I/R 人数推移")
        st.plotly_chart(_history_chart(result.history), use_container_width=True)
    with right:
        st.subheader("シミュレーション設定")
        st.json({
            "n_agents": n_agents,
            "initial_spreaders": initial_spreaders,
            "average_intimacy": average_intimacy,
            "max_steps": max_steps,
            "seed": seed,
        })

    st.subheader("時系列データ")
    st.dataframe(result.history, use_container_width=True, hide_index=True)

    st.download_button(
        "CSVをダウンロード",
        result.history.to_csv(index=False).encode("utf-8"),
        "rumor_history.csv",
        "text/csv",
    )
    st.download_button(
        "PNGをダウンロード",
        _history_png_bytes(result),
        "rumor_history.png",
        "image/png",
    )


def _history_chart(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["step"], y=history["susceptible"], mode="lines", name="S: 未認知", line={"color": STATE_COLORS[SUSCEPTIBLE]}))
    fig.add_trace(go.Scatter(x=history["step"], y=history["spreading"], mode="lines", name="I: 拡散中", line={"color": STATE_COLORS[SPREADING]}))
    fig.add_trace(go.Scatter(x=history["step"], y=history["stopped"], mode="lines", name="R: 停止", line={"color": STATE_COLORS[STOPPED]}))
    fig.update_layout(
        height=420,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        xaxis_title="ステップ",
        yaxis_title="人数",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def _history_png_bytes(result) -> bytes:
    buffer = io.BytesIO()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(result.history["step"], result.history["susceptible"], label="S", color=STATE_COLORS[SUSCEPTIBLE])
    ax.plot(result.history["step"], result.history["spreading"], label="I", color=STATE_COLORS[SPREADING])
    ax.plot(result.history["step"], result.history["stopped"], label="R", color=STATE_COLORS[STOPPED])
    ax.set_xlabel("Step")
    ax.set_ylabel("Agents")
    ax.set_title("Rumor spreading with average intimacy")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    return buffer.getvalue()


if __name__ == "__main__":
    main()
