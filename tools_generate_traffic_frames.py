from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
FRAME_DIR = ROOT / "assets" / "traffic_frames"
FRAME_DIR.mkdir(parents=True, exist_ok=True)

NETWORKS = ["road", "small_road"]
WIDTH = 1400
HEIGHT = 760
BACKGROUND = (3, 16, 32)
GRID = (9, 39, 75)
CYAN = (40, 215, 255)
MUTED = (124, 231, 255)
TEXT = (217, 247, 255)
NODE = (220, 245, 255)
STATION = (255, 188, 87)
STATION_LINE = (255, 241, 194)
LOAD_COLORS = {
    "空闲": (56, 189, 248),
    "畅通": (40, 215, 255),
    "繁忙": (255, 196, 87),
    "拥挤": (255, 107, 107),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def build_frames(network: str) -> None:
    network_dir = ROOT / "data" / "road_networks" / network
    simulation_dir = ROOT / "data" / "generated_traffic" / f"{network}_10000_24h_seed42"

    node_rows = read_csv(network_dir / "nodes.csv")
    edge_rows = read_csv(network_dir / "edges.csv")
    station_rows = read_csv(network_dir / "stations.csv")
    metric_rows = read_csv(simulation_dir / "edge_metrics.csv")

    nodes = {str(row["node_id"]): (float(row["lon"]), float(row["lat"])) for row in node_rows}
    edges = [
        (str(row["edge_id"]), str(row["node_id1"]), str(row["node_id2"]))
        for row in edge_rows
        if str(row["node_id1"]) in nodes and str(row["node_id2"]) in nodes
    ]
    stations = [(float(row["lon"]), float(row["lat"])) for row in station_rows]

    metrics_by_hour: dict[int, dict[str, dict[str, str]]] = {hour: {} for hour in range(24)}
    for row in metric_rows:
        metrics_by_hour[int(row["hour"])][str(row["edge_id"])] = row

    lon_values = [point[0] for point in nodes.values()]
    lat_values = [point[1] for point in nodes.values()]
    lon_min, lon_max = min(lon_values), max(lon_values)
    lat_min, lat_max = min(lat_values), max(lat_values)
    lon_pad = max((lon_max - lon_min) * 0.08, 0.001)
    lat_pad = max((lat_max - lat_min) * 0.08, 0.001)
    lon_min -= lon_pad
    lon_max += lon_pad
    lat_min -= lat_pad
    lat_max += lat_pad

    def project(lon: float, lat: float) -> tuple[float, float]:
        x = 52 + (lon - lon_min) / (lon_max - lon_min) * (WIDTH - 104)
        y = HEIGHT - 72 - (lat - lat_min) / (lat_max - lat_min) * (HEIGHT - 150)
        return x, y

    frame_paths: list[Path] = []
    for hour in range(24):
        image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
        draw = ImageDraw.Draw(image)

        for x in range(0, WIDTH, 40):
            draw.line((x, 0, x, HEIGHT), fill=GRID, width=1)
        for y in range(0, HEIGHT, 40):
            draw.line((0, y, WIDTH, y), fill=GRID, width=1)

        draw.rectangle((28, 24, 620, 110), outline=CYAN, width=2, fill=(5, 23, 47))
        draw.text((52, 43), f"{network.upper()} 24H TRAFFIC SIMULATION", fill=TEXT)
        draw.text((52, 75), "PNG FRAME LOOP - INTERACTION LOCKED", fill=MUTED)
        draw.rectangle((1140, 28, 1354, 92), fill=CYAN, outline=TEXT, width=2)
        draw.text((1172, 51), f"{hour:02d}:00", fill=BACKGROUND)

        hour_metrics = metrics_by_hour[hour]
        max_count = max((int(float(row.get("vehicle_count", 0) or 0)) for row in hour_metrics.values()), default=1)

        for edge_id, node1, node2 in edges:
            start_x, start_y = project(*nodes[node1])
            end_x, end_y = project(*nodes[node2])
            metrics = hour_metrics.get(edge_id, {})
            vehicle_count = int(float(metrics.get("vehicle_count", 0) or 0))
            load_level = metrics.get("load_level", "空闲")
            color = LOAD_COLORS.get(load_level, CYAN)
            width = 2 + int(6 * min(vehicle_count / max(max_count, 1), 1))
            draw.line((start_x, start_y, end_x, end_y), fill=color, width=width)

        for lon, lat in nodes.values():
            x, y = project(lon, lat)
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=NODE, outline=CYAN)

        for lon, lat in stations:
            x, y = project(lon, lat)
            draw.polygon([(x, y - 10), (x + 10, y), (x, y + 10), (x - 10, y)], fill=STATION, outline=STATION_LINE)

        frame_path = FRAME_DIR / f"{network}_{hour:02d}.png"
        image.save(frame_path)
        frame_paths.append(frame_path)

    frames = [Image.open(path) for path in frame_paths]
    animation_path = FRAME_DIR / f"{network}_24h.gif"
    frames[0].save(
        animation_path,
        save_all=True,
        append_images=frames[1:],
        duration=420,
        loop=0,
        optimize=False,
    )


if __name__ == "__main__":
    for network_name in NETWORKS:
        build_frames(network_name)
