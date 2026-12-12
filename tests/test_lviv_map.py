import math
from pathlib import Path

from assign import plan_delivery
from distances import build_graph, create_distance_matrix
from exact import solve_route_exact
from io_utils import read_input
from map_visualize import (
    expand_route_to_road_path,
    generate_lviv_map_html,
    shortest_path_nodes,
)
from mst import lower_bound, one_tree_lower_bound, solve_route_mst_approx
from validator import validate_solution

LVIV_DATA_PATH = "tests/data/lviv_novaposhta.json"


def test_lviv_dataset_valid_and_connected():
    data, error = read_input(LVIV_DATA_PATH)
    assert error == ""
    assert data is not None
    assert "coordinates" in data

    graph = build_graph(data)
    assert len(graph) == 16

    for node in graph:
        assert node in data["coordinates"]
        lat = data["coordinates"][node]["lat"]
        lon = data["coordinates"][node]["lon"]
        assert 49.75 <= lat <= 49.90
        assert 23.85 <= lon <= 24.15

    dist = create_distance_matrix(graph)
    for u in dist:
        for v in dist[u]:
            assert not math.isinf(dist[u][v])
            assert dist[u][v] >= 0


def test_lviv_pipeline_exact_and_mst_approx():
    data, error = read_input(LVIV_DATA_PATH)
    assert error == ""

    graph = build_graph(data)
    dist = create_distance_matrix(graph)
    warehouse = data["warehouse"]

    orders_ex, routes_ex, lengths_ex, unassigned_ex = plan_delivery(
        data, dist, solve_route_exact
    )
    assert unassigned_ex == []
    valid_ex, _ = validate_solution(data, orders_ex, routes_ex, lengths_ex, dist)
    assert valid_ex

    orders_ap, routes_ap, lengths_ap, unassigned_ap = plan_delivery(
        data, dist, solve_route_mst_approx
    )
    assert unassigned_ap == []
    valid_ap, _ = validate_solution(data, orders_ap, routes_ap, lengths_ap, dist)
    assert valid_ap

    for truck in data["trucks"]:
        tid = truck["id"]
        stops = routes_ex[tid][1:-1]
        lb = lower_bound(dist, warehouse, stops)
        ot = one_tree_lower_bound(dist, warehouse, stops)
        assert lb <= ot + 1e-6
        assert ot <= lengths_ex[tid] + 1e-6
        assert lengths_ex[tid] <= lengths_ap[tid] + 1e-6
        assert lengths_ap[tid] <= 2 * lb + 1e-6


def test_shortest_path_and_map_html_generation():
    data, error = read_input(LVIV_DATA_PATH)
    assert error == ""

    graph = build_graph(data)
    dist = create_distance_matrix(graph)
    orders, routes, lengths, _ = plan_delivery(data, dist, solve_route_exact)

    # Перевірка відновлення шляху по графу доріг (наприклад, від складу до Сихова)
    path = shortest_path_nodes(graph, "НП №1 (Склад)", "НП №16")
    assert path[0] == "НП №1 (Склад)"
    assert path[-1] == "НП №16"
    assert len(path) >= 3
    for i in range(len(path) - 1):
        assert path[i + 1] in graph[path[i]]

    expanded = expand_route_to_road_path(graph, routes[1])
    assert expanded[0] == data["warehouse"]
    assert expanded[-1] == data["warehouse"]

    out_file = Path("/tmp/test_lviv_routes_map.html")
    saved = generate_lviv_map_html(
        data, graph, dist, orders, routes, lengths, "exact", output_path=str(out_file)
    )
    html = Path(saved).read_text(encoding="utf-8")
    assert "leaflet" in html.lower()
    assert "НП №1 (Склад)" in html
    assert "НП №16" in html
    assert "Вантажівка" in html
    assert "Вершини графа" in html
    assert "btnPlay" in html
    assert "btnStep" in html
