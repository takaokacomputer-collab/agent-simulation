from __future__ import annotations

import io
import json
from dataclasses import asdict

from rumor_sim.plot_config import configure_matplotlib_cache

configure_matplotlib_cache()

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rumor_sim.export import export_history_png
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
    st.set_page_config(page_title="噂伝播シミュレーション", layout="wide")
    st.title("噂伝播エージェントシミュレーション")

    with st.sidebar:
        st.header("実験条件")
        n_agents = st.slider("エージェント数", 20, 300, 120, step=10)
        initial_spreaders = st.slider("初期拡散者数", 1, min(30, n_agents), 3)
        infection_probability = st.slider("感染確率", 0.0, 1.0, 0.22, step=0.01)
        stop_probability = st.slider("停止確率", 0.0, 1.0, 0.08, step=0.01)
        max_steps = st.slider("最大ステップ数", 5, 300, 80, step=5)
        seed = st.number_input("乱数シード", min_value=0, max_value=999999, value=42, step=1)

        st.header("ネットワーク")
        network_label = st.selectbox(
            "ネットワーク種別",
            ["ランダム", "スモールワールド", "スケールフリー"],
        )
        network_kind = {
            "ランダム": "random",
            "スモールワールド": "small_world",
            "スケールフリー": "scale_free",
        }[network_label]

        random_edge_probability = st.slider("ランダム接続確率", 0.005, 0.2, 0.04, step=0.005)
        small_world_k = st.select_slider("近傍数", options=[2, 4, 6, 8, 10], value=4)
        small_world_rewire_probability = st.slider("再配線確率", 0.0, 1.0, 0.1, step=0.01)
        scale_free_edges_per_node = st.slider("新規ノードあたり接続数", 1, min(8, n_agents - 1), 2)

    network_config = NetworkConfig(
        kind=network_kind,
        n_agents=n_agents,
        random_edge_probability=random_edge_probability,
        small_world_k=min(small_world_k, n_agents - 1 if (n_agents - 1) % 2 == 0 else n_agents - 2),
        small_world_rewire_probability=small_world_rewire_probability,
        scale_free_edges_per_node=scale_free_edges_per_node,
        seed=seed,
    )
    simulation_config = SimulationConfig(
        n_agents=n_agents,
        initial_spreaders=initial_spreaders,
        infection_probability=infection_probability,
        stop_probability=stop_probability,
        max_steps=max_steps,
        seed=seed,
    )

    network = generate_network(network_config)
    result = run_simulation(simulation_config, network)
    metrics = calculate_metrics(result.history)

    metric_columns = st.columns(4)
    metric_columns[0].metric("最終到達率", f"{metrics.final_reached_rate:.1%}")
    metric_columns[1].metric("最終到達人数", f"{metrics.final_reached} / {n_agents}")
    metric_columns[2].metric("ピーク拡散者数", metrics.peak_spreaders)
    metric_columns[3].metric("ピークステップ", metrics.peak_step)

    left, right = st.columns([1.1, 0.9])
    with left:
        st.subheader("S/I/R 人数推移")
        st.plotly_chart(_history_chart(result.history), use_container_width=True)

    with right:
        st.subheader("ネットワーク状態")
        selected_step = st.slider("表示ステップ", 0, len(result.states_by_step) - 1, len(result.states_by_step) - 1)
        st.plotly_chart(_network_chart(network, result.states_by_step[selected_step]), use_container_width=True)

    table_left, export_right = st.columns([1.2, 0.8])
    with table_left:
        st.subheader("時系列データ")
        st.dataframe(result.history, use_container_width=True, hide_index=True)

    with export_right:
        st.subheader("保存")
        csv_data = result.history.to_csv(index=False).encode("utf-8")
        metadata = {
            "simulation_config": asdict(simulation_config),
            "network_config": asdict(network_config),
            "metrics": metrics.to_dict(),
        }
        st.download_button("CSVをダウンロード", csv_data, "rumor_history.csv", "text/csv")
        st.download_button(
            "JSONをダウンロード",
            json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"),
            "rumor_metadata.json",
            "application/json",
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


def _network_chart(network, states: tuple[int, ...]) -> go.Figure:
    edge_x = []
    edge_y = []
    for a, b in network.edges:
        x0, y0 = network.positions[a]
        x1, y1 = network.positions[b]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    node_x = [position[0] for position in network.positions]
    node_y = [position[1] for position in network.positions]
    colors = [STATE_COLORS[state] for state in states]
    labels = [f"Agent {index}<br>{STATE_LABELS[state]}" for index, state in enumerate(states)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line={"width": 0.7, "color": "#c8c8c8"}, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            marker={"size": 9, "color": colors, "line": {"width": 0.5, "color": "#ffffff"}},
            text=labels,
            hoverinfo="text",
        )
    )
    fig.update_layout(
        height=520,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        showlegend=False,
        xaxis={"visible": False},
        yaxis={"visible": False, "scaleanchor": "x", "scaleratio": 1},
        plot_bgcolor="white",
    )
    return fig


def _history_png_bytes(result) -> bytes:
    buffer = io.BytesIO()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(result.history["step"], result.history["susceptible"], label="S: Unknown", color=STATE_COLORS[SUSCEPTIBLE])
    ax.plot(result.history["step"], result.history["spreading"], label="I: Spreading", color=STATE_COLORS[SPREADING])
    ax.plot(result.history["step"], result.history["stopped"], label="R: Stopped", color=STATE_COLORS[STOPPED])
    ax.set_xlabel("Step")
    ax.set_ylabel("Agents")
    ax.set_title("Rumor spreading over time")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    return buffer.getvalue()


if __name__ == "__main__":
    main()
