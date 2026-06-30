from __future__ import annotations

from data.traffic_simulation import generate_network_simulation, write_network_simulation

NETWORKS = ("road", "small_road")


def main() -> None:
    for network_key in NETWORKS:
        simulation = generate_network_simulation(network_key)
        output_dir = write_network_simulation(simulation)
        print(f"generated {network_key}: {output_dir}")


if __name__ == "__main__":
    main()
