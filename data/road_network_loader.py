from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
NETWORK_ROOT = ROOT_DIR / "data" / "road_networks"

NETWORKS = {
    "road": {
        "label": "番禺路网",
        "path": NETWORK_ROOT / "road",
    },
    "small_road": {
        "label": "小路网",
        "path": NETWORK_ROOT / "small_road",
    },
}


def get_network_options() -> dict[str, str]:
    return {key: config["label"] for key, config in NETWORKS.items() if config["path"].exists()}


@st.cache_data(show_spinner=False)
def load_road_network(network_key: str) -> dict[str, pd.DataFrame | str | int]:
    config = NETWORKS[network_key]
    data_dir = config["path"]

    nodes = pd.read_csv(data_dir / "nodes.csv")
    edges = pd.read_csv(data_dir / "edges.csv")
    stations = pd.read_csv(data_dir / "stations.csv")

    nodes["node_id"] = nodes["node_id"].astype(str)
    edges["node_id1"] = edges["node_id1"].astype(str)
    edges["node_id2"] = edges["node_id2"].astype(str)

    return {
        "label": config["label"],
        "nodes": nodes,
        "edges": edges,
        "stations": stations,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "station_count": len(stations),
    }
