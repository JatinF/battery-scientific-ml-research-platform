"""Interactive Streamlit + Plotly Research Dashboard.

Loads strictly from actual experiment artifacts in artifacts/ and data/processed/.
"""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Battery Scientific ML Research Platform", layout="wide")
st.title("Scientific Machine Learning for Lithium-Ion Battery Intelligence")

page = st.sidebar.radio(
    "Research Module",
    [
        "Battery Research Overview",
        "Cell Explorer",
        "Model Comparison",
        "Ablation Studies",
        "Physics Validation",
        "Research Report",
    ],
)

ART_DIR = Path("artifacts")
DATA_FILE = Path("data/processed/physics_simulated_cycles.json")

if page == "Battery Research Overview":
    st.subheader("Platform Summary")
    st.markdown(
        "All displayed metrics are loaded from executed artifacts under `artifacts/`. "
        "Measured experimental datasets (NASA, CALCE, MATR, HUST) are kept strictly distinct "
        "from physics-simulated ECM/PyBaMM trajectories."
    )
    manifest_path = Path("data/manifests/dataset_manifest.json")
    if manifest_path.exists():
        st.json(json.loads(manifest_path.read_text(encoding="utf-8")))
    else:
        st.info("Run `make preprocess` to generate a dataset manifest.")

elif page == "Cell Explorer":
    st.subheader("Cell Voltage, Temperature & Capacity Trajectories")
    if DATA_FILE.exists():
        records = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        cells = sorted({r["cell_id"] for r in records})
        selected = st.selectbox("Select Cell", cells)
        cell_recs = [r for r in records if r["cell_id"] == selected]
        cycles = [r["cycle_index"] for r in cell_recs]
        soh = [r["soh_pct"] for r in cell_recs]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cycles, y=soh, mode="lines+markers", name="SOH (%)"))
        fig.update_layout(xaxis_title="Cycle", yaxis_title="SOH (%)", title=f"Degradation Curve — {selected}")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run `make preprocess` to populate processed cycle data.")

elif page == "Model Comparison":
    st.subheader("Executed Model Benchmarks (Cell-Level Holdout)")
    bm_file = ART_DIR / "benchmark_results.json"
    if bm_file.exists():
        bm = json.loads(bm_file.read_text(encoding="utf-8"))
        st.caption(f"Provenance: {bm['provenance']} | Split: {bm['split_strategy']} | Cells: {bm['n_cells']}")
        st.dataframe(bm["results"], use_container_width=True)
    else:
        st.info("Run `make benchmark` to generate benchmark results.")

elif page == "Ablation Studies":
    st.subheader("Controlled BatteryFusion Ablations (ABL-001 to ABL-010)")
    ab_file = ART_DIR / "ablation_results.json"
    if ab_file.exists():
        ab = json.loads(ab_file.read_text(encoding="utf-8"))
        st.dataframe(ab["ablations"], use_container_width=True)
    else:
        st.info("Run `make ablation` to generate ablation results.")

elif page == "Physics Validation":
    st.subheader("Physics Constraint Violation Rates")
    bm_file = ART_DIR / "benchmark_results.json"
    if bm_file.exists():
        bm = json.loads(bm_file.read_text(encoding="utf-8"))
        rows = [r for r in bm["results"] if r.get("physics_violation_rate") is not None]
        fig = go.Figure(
            go.Bar(
                x=[r["model"] for r in rows],
                y=[r["physics_violation_rate"] for r in rows],
            )
        )
        fig.update_layout(yaxis_title="Violation Rate", title="Physical Feasibility Violation Rate by Model")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Run `make benchmark` first.")

elif page == "Research Report":
    rep = Path("reports/research_summary.md")
    if rep.exists():
        st.markdown(rep.read_text(encoding="utf-8"))
    else:
        st.info("Run `make research-report` to generate the summary.")
