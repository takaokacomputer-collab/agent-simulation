from __future__ import annotations

import io
import json
from dataclasses import asdict

from rumor_sim.plot_config import configure_matplotlib_cache

configure_matplotlib_cache()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rumor_sim.export import export_history_png
from rumor_sim.metrics import calculate_metrics
from rumor_sim.model import SPREADING, STOPPED, SUSCEPTIBLE, SimulationConfig, run_simulation
from rumor_sim.network import Network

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


def _format_agent_name(index: int) -> str:
    digits = "０１２３４５６７８９"
    return "エージェント" + "".join(digits[int(d)] for d in str(index + 1))


def main() -> None:
    st.set_page_config(page_title="可変条件エージェントシミュレーション", layout="wide")
    st.title("項目を追加・削除できるエージェントシミュレーション")

    with st.sidebar:
        st.header("実験条件")
        n_agents = 5
        agent_names = [_format_agent_name(i) for i in range(n_agents)]
        st.write("エージェント数: 5人固定")
        initial_spreaders = st.slider("初期拡散者数", 1, n_agents, 3)
        max_steps = 20
        st.write("最大ステップ数: 20固定")
        seed = st.number_input("乱数シード", min_value=0, max_value=999999, value=42, step=1)

        directed_pairs = [(a, b) for a in range(n_agents) for b in range(n_agents) if a != b]
        if "edge_intimacies" not in st.session_state or len(st.session_state.edge_intimacies) != len(directed_pairs):
            st.session_state.edge_intimacies = [0.5] * len(directed_pairs)

        st.header("それぞれの見た親密度")
        st.write("各エージェントが他のエージェントをどう見ているかを0.0〜1.0で調整してください。")
        for idx, (a, b) in enumerate(directed_pairs):
            st.session_state.edge_intimacies[idx] = st.slider(
                f"{agent_names[a]} → {agent_names[b]}",
                0.0,
                1.0,
                st.session_state.edge_intimacies[idx],
                step=0.05,
                key=f"edge_intimacy_{idx}",
            )

        st.header("ネットワーク")
        st.write("このシミュレーションでは5人の完全グラフを使い、全員の親密度を直接反映します。")
        st.markdown(
            "[以前の実装を見る](file:///c:/github/agent-simulation/archive/previous_simulation/README.md)"
        )

    simulation_config = SimulationConfig(
        n_agents=n_agents,
        initial_spreaders=initial_spreaders,
        max_steps=max_steps,
        seed=seed,
    )

    directed_pairs = [(a, b) for a in range(n_agents) for b in range(n_agents) if a != b]
    undirected_edges = [(a, b) for a in range(n_agents) for b in range(a + 1, n_agents)]
    adjacency = tuple(tuple(j for j in range(n_agents) if j != i) for i in range(n_agents))
    positions = _circular_positions(n_agents)
    intimacy_weights = _build_edge_intimacy_weights(
        n_agents,
        directed_pairs,
        st.session_state.edge_intimacies,
    )
    network = Network(
        adjacency=adjacency,
        edges=tuple(undirected_edges),
        positions=positions,
        intimacy_weights=intimacy_weights,
    )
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
        st.plotly_chart(_network_chart(network, result.states_by_step[selected_step], agent_names), use_container_width=True)
        st.subheader("噂伝播関係")
        st.plotly_chart(
            _transmission_chart(network, result.transmissions, selected_step, agent_names),
            use_container_width=True,
        )

    table_left, export_right = st.columns([1.2, 0.8])
    with table_left:
        st.subheader("時系列データ")
        st.dataframe(result.history, use_container_width=True, hide_index=True)

        st.subheader("エージェントプロフィール")
        selected_agent = st.selectbox("プロフィールを開く", agent_names, index=0)
        selected_index = agent_names.index(selected_agent)
        profile_df = _agent_profile_df(selected_index, agent_names, directed_pairs, st.session_state.edge_intimacies)
        st.table(profile_df)

    with export_right:
        st.subheader("保存")
        csv_data = result.history.to_csv(index=False).encode("utf-8")
        metadata = {
            "simulation_config": asdict(simulation_config),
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


def _network_chart(network, states: tuple, agent_names: list[str]) -> go.Figure:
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
    labels = [f"{agent_names[index]}<br>{STATE_LABELS[state]}" for index, state in enumerate(states)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line={"width": 0.7, "color": "#c8c8c8"}, hoverinfo="skip"))
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            marker={"size": 16, "color": colors, "line": {"width": 1, "color": "#ffffff"}},
            text=agent_names,
            textposition="bottom center",
            hoverinfo="text",
            textfont={"size": 12},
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


def _transmission_chart(network, transmissions, selected_step: int, agent_names: list[str]) -> go.Figure:
    node_x = [position[0] for position in network.positions]
    node_y = [position[1] for position in network.positions]
    fig = go.Figure()

    # Draw pentagon outline
    cycle_edges = list(range(len(network.positions))) + [0]
    outline_x = [network.positions[i][0] for i in cycle_edges]
    outline_y = [network.positions[i][1] for i in cycle_edges]
    fig.add_trace(go.Scatter(x=outline_x, y=outline_y, mode="lines", line={"width": 1, "color": "#cccccc"}, hoverinfo="skip"))

    # Draw directed transmission arrows up to selected step
    for step, source, target in transmissions:
        if step > selected_step:
            continue
        x0, y0 = network.positions[source]
        x1, y1 = network.positions[target]
        fig.add_annotation(
            x=x1,
            y=y1,
            ax=x0,
            ay=y0,
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1,
            arrowwidth=2,
            arrowcolor="#d14c45",
            opacity=0.8,
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            marker={"size": 16, "color": "#4776b4", "line": {"width": 1, "color": "#ffffff"}},
            text=agent_names,
            textposition="bottom center",
            hoverinfo="text",
            textfont={"size": 12},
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


def _circular_positions(n_agents: int) -> tuple[tuple[float, float], ...]:
    angles = [2 * 3.141592653589793 * i / n_agents for i in range(n_agents)]
    return tuple((float(np.cos(angle)), float(np.sin(angle))) for angle in angles)


def _build_edge_intimacy_weights(
    n_agents: int,
    edges,
    edge_intimacies,
) -> tuple[tuple[float, ...], ...]:
    adjacency = tuple(tuple(j for j in range(n_agents) if j != i) for i in range(n_agents))
    weight_map = [dict() for _ in range(n_agents)]
    for (a, b), intimacy in zip(edges, edge_intimacies):
        weight_map[a][b] = intimacy
        weight_map[b][a] = intimacy
    return tuple(
        tuple(weight_map[node][neighbor] for neighbor in adjacency[node])
        for node in range(n_agents)
    )


def _agent_profile_df(agent_index: int, agent_names: list[str], directed_pairs, edge_intimacies) -> pd.DataFrame:
    rows = []
    for (a, b), intimacy in zip(directed_pairs, edge_intimacies):
        if a == agent_index:
            rows.append({"相手": agent_names[b], "あなたから見た親密度": intimacy})
    return pd.DataFrame(rows)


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
