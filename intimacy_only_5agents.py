from __future__ import annotations

import io
import json
from dataclasses import asdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rumor_sim.metrics import calculate_metrics
from rumor_sim.model import SPREADING, STOPPED, SUSCEPTIBLE, SimulationConfig, run_simulation
from rumor_sim.network import Network
from pathlib import Path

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
    st.set_page_config(page_title="親密度のみ変更できるエージェントシミュレーション", layout="wide")
    st.title("親密度のみを変更できる 5人エージェントシミュレーション")

    n_agents = 5
    agent_names = [_format_agent_name(i) for i in range(n_agents)]
    directed_pairs = [(a, b) for a in range(n_agents) for b in range(n_agents) if a != b]

    with st.sidebar:
        st.header("実験条件")
        st.write("エージェント数: 5人固定")
        st.write("初期拡散者数: 1固定")
        st.write("最大ステップ数: 20固定")
        seed = st.slider("乱数シード", 1, 100, 42, step=1)
        st.markdown("---")
        st.header("親密度設定 (双方向可) ")
        st.write("各エージェントが他のエージェントをどう見ているかを、0.0〜1.0で調整します。左右双方を個別に設定できます。")

        # initialize directed perceptions if missing
        if "edge_intimacies" not in st.session_state or len(st.session_state.edge_intimacies) != len(directed_pairs):
            st.session_state.edge_intimacies = [0.5] * len(directed_pairs)

        # Present sliders grouped by perceiver for usability
        for a in range(n_agents):
            # show simple header like 'エージェント1'
            with st.expander(f"{agent_names[a]}", expanded=(a == 0)):
                cols = st.columns(2)
                for idx, (p, q) in enumerate(directed_pairs):
                    if p != a:
                        continue
                    col = cols[0] if (q % 2 == 0) else cols[1]
                    # concise label like '1→2' to avoid wrapping
                    label = f"{p+1}→{q+1}"
                    st.session_state.edge_intimacies[idx] = col.slider(
                        label,
                        0.0,
                        1.0,
                        st.session_state.edge_intimacies[idx],
                        step=0.05,
                        key=f"edge_intimacy_{idx}",
                    )

        st.markdown("---")
        st.caption("※ 表示は 'あなたから見た親密度' の行列です。値が高いほど伝播確率が上がります。")

        run_seed_summary = st.checkbox("乱数シード1〜100をまとめて集計する", value=st.session_state.get("run_seed_summary", False))
        st.session_state.run_seed_summary = run_seed_summary

    simulation_config = SimulationConfig(n_agents=n_agents, initial_spreaders=1, max_steps=20, seed=seed)
    adjacency = tuple(tuple(j for j in range(n_agents) if j != i) for i in range(n_agents))
    positions = _circular_positions(n_agents)
    intimacy_weights = _build_directed_intimacy_weights(n_agents, directed_pairs, st.session_state.edge_intimacies)
    network = Network(adjacency=adjacency, edges=tuple((min(a, b), max(a, b)) for a, b in directed_pairs if a < b), positions=positions, intimacy_weights=intimacy_weights)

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
        st.plotly_chart(_transmission_chart(network, result.transmissions, selected_step, agent_names), use_container_width=True)

    if st.session_state.get("run_seed_summary", False):
        seed_summary_df = _run_seed_summary(
            n_agents,
            adjacency,
            tuple((min(a, b), max(a, b)) for a, b in directed_pairs if a < b),
            positions,
            intimacy_weights,
            simulation_config.max_steps,
        )
        st.subheader("乱数シード1〜100の集計結果")
        st.markdown("乱数シードを1から100まで変えたときの最終到達率と到達人数の推移を表示します。")
        st.plotly_chart(_seed_summary_chart(seed_summary_df), use_container_width=True)
        st.dataframe(seed_summary_df, use_container_width=True)
        csv_summary = seed_summary_df.to_csv(index=False).encode("utf-8")
        st.download_button("シード集計結果をCSVでダウンロード", csv_summary, "seed_summary.csv", "text/csv")

    table_left, export_right = st.columns([1.2, 0.8])
    with table_left:
        st.subheader("時系列データ")
        st.dataframe(result.history, use_container_width=True, hide_index=True)

        st.subheader("エージェントプロフィール")
        # build profiles dict and matrix for display
        profiles = _profiles_dict(directed_pairs, st.session_state.edge_intimacies, agent_names)
        matrix_df = _profiles_matrix(profiles, agent_names)
        st.caption("行: 発話者（あなた）、列: 対象。対角は空です。")
        st.dataframe(matrix_df.style.format("{:.2f}"), use_container_width=True)

        selected_agent = st.selectbox("個別プロフィールを表示", agent_names, index=0)
        selected_index = agent_names.index(selected_agent)
        st.table(_agent_profile_df(selected_index, agent_names, directed_pairs, st.session_state.edge_intimacies))

        # file save / download options
        load_col, save_col, download_col = st.columns([1, 1, 1])
        # load per-agent profile if exists
        if load_col.button(f"{selected_agent} のプロフィールを読み込む"):
            loaded = _load_agent_profile(selected_index, agent_names)
            if loaded is None:
                st.warning("保存されたプロフィールが見つかりませんでした: agent_profiles フォルダを確認してください。")
            else:
                _apply_profiles_to_session(loaded, agent_names, directed_pairs)
                st.success(f"{selected_agent} のプロフィールを読み込み、適用しました。")

        if save_col.button(f"{selected_agent} のプロフィールをファイル保存"):
            path = _save_agent_profile(selected_index, profiles, agent_names)
            st.success(f"{selected_agent} のプロフィールを保存しました: {path}")

        download_col.download_button(
            "全員プロフィールをダウンロード (JSON)",
            json.dumps(profiles, ensure_ascii=False, indent=2).encode("utf-8"),
            "agent_profiles.json",
            "application/json",
        )

        st.markdown("---")
        st.write("一括読み込み / 一括適用")
        uploaded = st.file_uploader("プロフィール JSON をアップロードして適用", type=["json"])
        if uploaded is not None:
            try:
                uploaded_profiles = json.load(uploaded)
                _apply_profiles_to_session(uploaded_profiles, agent_names, directed_pairs)
                st.success("アップロードされたプロフィールを適用しました。")
            except Exception as e:
                st.error(f"アップロードに失敗しました: {e}")

        if st.button("初期値 (agents_5.json の default) を適用"):
            default = _load_agents_defaults()
            _apply_profiles_to_session(default, agent_names, directed_pairs)
            st.success("初期値を適用しました。")

    with export_right:
        st.subheader("保存")
        csv_data = result.history.to_csv(index=False).encode("utf-8")
        metadata = {
            "simulation_config": asdict(simulation_config),
            "metrics": metrics.to_dict(),
        }
        st.download_button("CSV をダウンロード", csv_data, "rumor_history.csv", "text/csv")
        st.download_button(
            "JSON をダウンロード",
            json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"),
            "rumor_metadata.json",
            "application/json",
        )
        st.download_button(
            "PNG をダウンロード",
            _history_png_bytes(result),
            "rumor_history.png",
            "image/png",
        )


def _build_directed_intimacy_weights(n_agents: int, directed_pairs, edge_intimacies) -> tuple[tuple[float, ...], ...]:
    adjacency = tuple(tuple(j for j in range(n_agents) if j != i) for i in range(n_agents))
    weight_map = [dict() for _ in range(n_agents)]
    for (a, b), intimacy in zip(directed_pairs, edge_intimacies):
        # convert perceived intimacy to a transmission probability
        weight_map[a][b] = _map_intimacy_to_prob(float(intimacy))
    return tuple(tuple(weight_map[node][neighbor] for neighbor in adjacency[node]) for node in range(n_agents))


def _map_intimacy_to_prob(intimacy: float) -> float:
    """Map a 0.0-1.0 intimacy value to a transmission probability.

    Ensures a baseline probability and increases with intimacy.
    """
    return float(0.1 + 0.9 * np.clip(intimacy, 0.0, 1.0))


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


def _network_chart(network: Network, states: tuple[int, ...], agent_names: list[str]) -> go.Figure:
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


def _transmission_chart(network: Network, transmissions, selected_step: int, agent_names: list[str]) -> go.Figure:
    node_x = [position[0] for position in network.positions]
    node_y = [position[1] for position in network.positions]
    fig = go.Figure()

    cycle_edges = list(range(len(network.positions))) + [0]
    outline_x = [network.positions[i][0] for i in cycle_edges]
    outline_y = [network.positions[i][1] for i in cycle_edges]
    fig.add_trace(go.Scatter(x=outline_x, y=outline_y, mode="lines", line={"width": 1, "color": "#cccccc"}, hoverinfo="skip"))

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


@st.cache_data
def _run_seed_summary(
    n_agents: int,
    adjacency: tuple[tuple[int, ...], ...],
    edges: tuple[tuple[int, int], ...],
    positions: tuple[tuple[float, float], ...],
    intimacy_weights: tuple[tuple[float, ...], ...],
    max_steps: int,
) -> pd.DataFrame:
    rows = []
    network = Network(adjacency=adjacency, edges=edges, positions=positions, intimacy_weights=intimacy_weights)
    for seed in range(1, 101):
        result = run_simulation(
            SimulationConfig(n_agents=n_agents, initial_spreaders=1, max_steps=max_steps, seed=seed),
            network,
        )
        metrics = calculate_metrics(result.history)
        rows.append(
            {
                "seed": seed,
                "final_reached": metrics.final_reached,
                "final_reached_rate": metrics.final_reached_rate,
                "peak_spreaders": metrics.peak_spreaders,
                "peak_step": metrics.peak_step,
                "duration_steps": metrics.duration_steps,
            }
        )
    return pd.DataFrame(rows)


def _seed_summary_chart(seed_summary_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=seed_summary_df["seed"],
            y=seed_summary_df["final_reached_rate"],
            mode="lines+markers",
            name="最終到達率",
            line={"color": "#d14c45"},
            hovertemplate="シード=%{x}<br>到達率=%{y:.0%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=seed_summary_df["seed"],
            y=seed_summary_df["final_reached"],
            mode="lines+markers",
            name="最終到達人数",
            line={"color": "#4776b4"},
            yaxis="y2",
            hovertemplate="シード=%{x}<br>到達人数=%{y}<extra></extra>",
        )
    )
    fig.update_layout(
        height=420,
        margin={"l": 30, "r": 40, "t": 40, "b": 40},
        xaxis_title="乱数シード",
        yaxis_title="最終到達率",
        yaxis2={
            "title": "最終到達人数",
            "overlaying": "y",
            "side": "right",
            "range": [0, seed_summary_df["final_reached"].max() + 1],
        },
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1},
    )
    return fig


def _agent_profile_df(agent_index: int, agent_names: list[str], directed_pairs, edge_intimacies) -> pd.DataFrame:
    rows = []
    for (a, b), intimacy in zip(directed_pairs, edge_intimacies):
        if a == agent_index:
            rows.append({"相手": agent_names[b], "あなたから見た親密度": intimacy})
    return pd.DataFrame(rows)


def _profiles_dict(directed_pairs, edge_intimacies, agent_names: list[str]) -> dict:
    profiles: dict[str, dict[str, float]] = {name: {} for name in agent_names}
    for (a, b), intimacy in zip(directed_pairs, edge_intimacies):
        profiles[agent_names[a]][agent_names[b]] = float(intimacy)
    return profiles


def _profiles_matrix(profiles: dict, agent_names: list[str]) -> pd.DataFrame:
    # create a matrix DataFrame where rows are perceivers and columns are targets
    df = pd.DataFrame(index=agent_names, columns=agent_names, dtype=float)
    for a in agent_names:
        for b in agent_names:
            if a == b:
                df.loc[a, b] = float('nan')
            else:
                df.loc[a, b] = profiles.get(a, {}).get(b, 0.0)
    return df


def _save_agent_profile(agent_index: int, profiles: dict, agent_names: list[str]) -> str:
    out_dir = Path.cwd() / "agent_profiles"
    out_dir.mkdir(parents=True, exist_ok=True)
    agent_name = agent_names[agent_index]
    out_path = out_dir / f"{agent_name}_profile.json"
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump({agent_name: profiles[agent_name]}, fh, ensure_ascii=False, indent=2)
    return str(out_path)


def _load_agent_profile(agent_index: int, agent_names: list[str]) -> dict | None:
    out_dir = Path.cwd() / "agent_profiles"
    agent_name = agent_names[agent_index]
    in_path = out_dir / f"{agent_name}_profile.json"
    if not in_path.exists():
        return None
    with in_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data


def _apply_profiles_to_session(profiles: dict, agent_names: list[str], directed_pairs) -> None:
    # profiles is mapping agent_name -> {target_name: value}
    # update st.session_state.edge_intimacies in-place
    mapping: dict[tuple[int, int], float] = {}
    name_to_idx = {name: idx for idx, name in enumerate(agent_names)}
    for a_name, targets in profiles.items():
        a_idx = name_to_idx.get(a_name)
        if a_idx is None:
            continue
        for b_name, val in targets.items():
            b_idx = name_to_idx.get(b_name)
            if b_idx is None:
                continue
            mapping[(a_idx, b_idx)] = float(val)

    # apply mapping to edge_intimacies list
    for idx, (a, b) in enumerate(directed_pairs):
        if (a, b) in mapping:
            st.session_state.edge_intimacies[idx] = mapping[(a, b)]


def _load_agents_defaults() -> dict:
    # read agents_5.json and produce default profiles mapping
    agents_file = Path.cwd() / "agents_5.json"
    defaults: dict = {}
    if not agents_file.exists():
        return defaults
    with agents_file.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    agent_names = [a.get("name") for a in data.get("agents", [])]
    default_val = float(data.get("default_edge_intimacy", 0.5))
    for name in agent_names:
        defaults[name] = {other: default_val for other in agent_names if other != name}
    return defaults


def _circular_positions(n_agents: int) -> tuple[tuple[float, float], ...]:
    angles = [2 * np.pi * i / n_agents for i in range(n_agents)]
    return tuple((float(np.cos(angle)), float(np.sin(angle))) for angle in angles)


def _history_png_bytes(result) -> bytes:
    buffer = io.BytesIO()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(result.history["step"], result.history["susceptible"], label="S: 未認知", color=STATE_COLORS[SUSCEPTIBLE])
    ax.plot(result.history["step"], result.history["spreading"], label="I: 拡散中", color=STATE_COLORS[SPREADING])
    ax.plot(result.history["step"], result.history["stopped"], label="R: 停止", color=STATE_COLORS[STOPPED])
    ax.set_xlabel("ステップ")
    ax.set_ylabel("エージェント数")
    ax.set_title("噂伝播の推移")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    return buffer.getvalue()


if __name__ == "__main__":
    main()
