from __future__ import annotations

from math import atan2, cos, radians, sin, sqrt

import pandas as pd


EARTH_RADIUS_KM = 6371.0


def _require_networkx():
    try:
        import networkx as nx
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "networkx is required only when regenerating traffic simulations. "
            "Install project requirements before running tools_generate_traffic_simulation.py."
        ) from exc
    return nx


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1_rad, lon1_rad = radians(lat1), radians(lon1)
    lat2_rad, lon2_rad = radians(lat2), radians(lon2)
    delta_lat = lat2_rad - lat1_rad
    delta_lon = lon2_rad - lon1_rad
    value = sin(delta_lat / 2) ** 2 + cos(lat1_rad) * cos(lat2_rad) * sin(delta_lon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * atan2(sqrt(value), sqrt(1 - value))


def _edge_aliases(edge_id: str) -> set[str]:
    value = str(edge_id)
    if value.startswith("-"):
        return {value, value[1:]}
    return {value, f"-{value}"}


def prepare_network_graph(nodes: pd.DataFrame, edges: pd.DataFrame, stations: pd.DataFrame) -> dict:
    nx = _require_networkx()
    node_lookup = nodes.set_index("node_id")[["lat", "lon"]].to_dict("index")
    graph = nx.Graph()

    edge_records: list[dict] = []
    edge_lengths: dict[str, float] = {}
    station_edge_map: dict[str, list[str]] = {}

    for row in edges.itertuples(index=False):
        edge_id = str(row.edge_id)
        node1 = str(row.node_id1)
        node2 = str(row.node_id2)
        if node1 not in node_lookup or node2 not in node_lookup:
            continue
        start = node_lookup[node1]
        end = node_lookup[node2]
        length_km = haversine_km(start["lat"], start["lon"], end["lat"], end["lon"])
        length_km = max(length_km, 0.03)
        graph.add_edge(node1, node2, edge_id=edge_id, weight=length_km, length_km=length_km)
        edge_lengths[edge_id] = length_km
        edge_records.append(
            {
                "edge_id": edge_id,
                "node_id1": node1,
                "node_id2": node2,
                "length_km": length_km,
            }
        )

    for row in stations.itertuples(index=False):
        for edge_id in _edge_aliases(str(row.edge)):
            station_edge_map.setdefault(edge_id, []).append(str(row.station_id))

    prepared_edges = pd.DataFrame(edge_records)
    return {
        "graph": graph,
        "prepared_edges": prepared_edges,
        "edge_lengths": edge_lengths,
        "node_lookup": node_lookup,
        "station_edge_map": station_edge_map,
    }


def sample_od_pairs(nodes: pd.DataFrame, count: int, rng) -> list[tuple[str, str]]:
    node_ids = nodes["node_id"].astype(str).to_numpy()
    if len(node_ids) < 2:
        return []

    origins = rng.choice(node_ids, size=count, replace=True)
    destinations = rng.choice(node_ids, size=count, replace=True)
    same_mask = origins == destinations
    while same_mask.any():
        destinations[same_mask] = rng.choice(node_ids, size=int(same_mask.sum()), replace=True)
        same_mask = origins == destinations

    return list(zip(origins.astype(str), destinations.astype(str)))


def shortest_path_edges(graph, origin: str, destination: str) -> list[str]:
    nx = _require_networkx()
    try:
        node_path = nx.shortest_path(graph, origin, destination, weight="weight")
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return []

    edge_ids: list[str] = []
    for start, end in zip(node_path[:-1], node_path[1:]):
        edge_data = graph.get_edge_data(start, end)
        if edge_data:
            edge_ids.append(str(edge_data["edge_id"]))
    return edge_ids


def select_charging_station_for_path(path_edge_ids: list[str], station_edge_map: dict[str, list[str]], rng) -> str | None:
    station_ids: list[str] = []
    for edge_id in path_edge_ids:
        for alias in _edge_aliases(str(edge_id)):
            station_ids.extend(station_edge_map.get(alias, []))
    if not station_ids:
        return None
    return str(rng.choice(station_ids))
