from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BOUNDARY_PATH = ROOT / "assets" / "panyu_boundary.json"
OUTPUT_PATH = ROOT / "assets" / "panyu_osm_roads.geojson"


def load_bbox() -> tuple[float, float, float, float]:
    payload = json.loads(BOUNDARY_PATH.read_text(encoding="utf-8"))
    polyline = payload["districts"][0]["polyline"].split("|")[0]
    lon_values: list[float] = []
    lat_values: list[float] = []
    for point in polyline.split(";"):
        lon, lat = point.split(",")
        lon_values.append(float(lon))
        lat_values.append(float(lat))
    return min(lat_values), min(lon_values), max(lat_values), max(lon_values)


def overpass_query(south: float, west: float, north: float, east: float) -> str:
    return f"""
[out:json][timeout:180];
(
  way["highway"]["highway"!~"footway|path|steps|cycleway|pedestrian|track|service"]({south},{west},{north},{east});
);
out geom;
"""


def convert_to_geojson(payload: dict) -> dict:
    features = []
    for element in payload.get("elements", []):
        geometry = element.get("geometry")
        if element.get("type") != "way" or not geometry:
            continue
        coordinates = [[point["lon"], point["lat"]] for point in geometry]
        tags = element.get("tags", {})
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": element.get("id"),
                    "name": tags.get("name", ""),
                    "highway": tags.get("highway", ""),
                },
                "geometry": {"type": "LineString", "coordinates": coordinates},
            }
        )
    return {"type": "FeatureCollection", "features": features}


def main() -> None:
    south, west, north, east = load_bbox()
    data = urllib.parse.urlencode({"data": overpass_query(south, west, north, east)}).encode("utf-8")
    request = urllib.request.Request(
        "https://overpass-api.de/api/interpreter",
        data=data,
        headers={
            "User-Agent": "dual-visualization-map-loader/1.0",
            "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
            "Accept": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=240) as response:
        payload = json.loads(response.read().decode("utf-8"))
    geojson = convert_to_geojson(payload)
    OUTPUT_PATH.write_text(json.dumps(geojson, ensure_ascii=False), encoding="utf-8")
    print(f"saved {len(geojson['features'])} roads to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
