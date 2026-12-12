import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assign import plan_delivery
from distances import build_graph, create_distance_matrix
from exact import solve_route_exact
from heuristics import solve_route_ant, solve_route_nn
from io_utils import read_input
from map_visualize import (
    expand_route_to_road_path,
    generate_map_image,
    shortest_path_nodes,
)
from mst import lower_bound, one_tree_lower_bound, solve_route_mst_approx
from validator import validate_solution

LVIV_DATA_PATH = str(ROOT / "tests" / "data" / "lviv_novaposhta.json")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_lviv_dataset_valid_and_connected():
    """
    >>> test_lviv_dataset_valid_and_connected()
    True
    """
    data, error = read_input(LVIV_DATA_PATH)
    if error != "" or data is None or "coordinates" not in data:
        return False

    graph = build_graph(data)
    if len(graph) != 16:
        return False

    for node in graph:
        if node not in data["coordinates"]:
            return False
        lat = data["coordinates"][node]["lat"]
        lon = data["coordinates"][node]["lon"]
        if not (49.75 <= lat <= 49.90 and 23.85 <= lon <= 24.15):
            return False

    dist = create_distance_matrix(graph)
    for u in dist:
        for v in dist[u]:
            if math.isinf(dist[u][v]) or dist[u][v] < 0:
                return False
    return True


def test_lviv_pipeline_exact_and_mst_approx():
    """
    >>> test_lviv_pipeline_exact_and_mst_approx()
    True
    """
    data, error = read_input(LVIV_DATA_PATH)
    if error != "":
        return False

    graph = build_graph(data)
    dist = create_distance_matrix(graph)
    warehouse = data["warehouse"]

    orders_ex, routes_ex, lengths_ex, unassigned_ex = plan_delivery(
        data, dist, solve_route_exact
    )
    if unassigned_ex != []:
        return False
    valid_ex, _ = validate_solution(data, orders_ex, routes_ex, lengths_ex, dist)
    if not valid_ex:
        return False

    orders_ap, routes_ap, lengths_ap, unassigned_ap = plan_delivery(
        data, dist, solve_route_mst_approx
    )
    if unassigned_ap != []:
        return False
    valid_ap, _ = validate_solution(data, orders_ap, routes_ap, lengths_ap, dist)
    if not valid_ap:
        return False

    for truck in data["trucks"]:
        tid = truck["id"]
        stops = routes_ex[tid][1:-1]
        lb = lower_bound(dist, warehouse, stops)
        ot = one_tree_lower_bound(dist, warehouse, stops)
        if lb > ot + 1e-6:
            return False
        if ot > lengths_ex[tid] + 1e-6:
            return False
        if lengths_ex[tid] > lengths_ap[tid] + 1e-6:
            return False
        if lengths_ap[tid] > 2 * lb + 1e-6:
            return False
    return True


def test_shortest_path_and_map_image_generation():
    """
    >>> test_shortest_path_and_map_image_generation()
    True
    """
    data, error = read_input(LVIV_DATA_PATH)
    if error != "":
        return False

    graph = build_graph(data)
    dist = create_distance_matrix(graph)
    orders, routes, lengths, _ = plan_delivery(data, dist, solve_route_exact)

    # Перевірка відновлення шляху по графу доріг (наприклад, від складу до Сихова)
    path = shortest_path_nodes(graph, "НП №1 (Склад)", "НП №16")
    if path[0] != "НП №1 (Склад)" or path[-1] != "НП №16" or len(path) < 3:
        return False
    for i in range(len(path) - 1):
        if path[i + 1] not in graph[path[i]]:
            return False

    expanded = expand_route_to_road_path(graph, routes[1])
    if expanded[0] != data["warehouse"] or expanded[-1] != data["warehouse"]:
        return False

    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = Path(tmpdir) / "test_lviv_routes_map.png"
        saved = generate_map_image(
            data, graph, dist, orders, routes, lengths, "exact", output_path=str(out_file)
        )
        raw = Path(saved).read_bytes()
        return len(raw) > 1000 and raw.startswith(PNG_SIGNATURE)


def test_lviv_pipeline_heuristics():
    """
    >>> test_lviv_pipeline_heuristics()
    True
    """
    data, error = read_input(LVIV_DATA_PATH)
    if error != "":
        return False

    graph = build_graph(data)
    dist = create_distance_matrix(graph)

    _, _, lengths_ex, unassigned_ex = plan_delivery(data, dist, solve_route_exact)
    if unassigned_ex != []:
        return False

    for solver in (solve_route_nn, solve_route_ant):
        orders, routes, lengths, unassigned = plan_delivery(data, dist, solver)
        if unassigned != []:
            return False
        valid, _ = validate_solution(data, orders, routes, lengths, dist)
        if not valid:
            return False
        for truck in data["trucks"]:
            tid = truck["id"]
            if lengths_ex[tid] > lengths[tid] + 1e-6:
                return False
    return True


def test_lviv_large_dataset_and_pipeline():
    """
    >>> test_lviv_large_dataset_and_pipeline()
    True
    """
    data, error = read_input(str(ROOT / "tests" / "data" / "lviv_large.json"))
    if error != "" or len(data["trucks"]) != 6 or len(data["orders"]) != 36 or len(data["roads"]) < 50:
        return False

    graph = build_graph(data)
    if len(graph) != 28:
        return False
    dist = create_distance_matrix(graph)
    if not all(not math.isinf(dist[u][v]) for u in dist for v in dist[u]):
        return False

    last_res = None
    for solver in (solve_route_exact, solve_route_ant, solve_route_nn, solve_route_mst_approx):
        orders, routes, lengths, unassigned = plan_delivery(data, dist, solver)
        if unassigned != []:
            return False
        valid, _ = validate_solution(data, orders, routes, lengths, dist)
        if not valid:
            return False
        last_res = (orders, routes, lengths)

    orders, routes, lengths = last_res
    with tempfile.TemporaryDirectory() as tmpdir:
        out_png = Path(tmpdir) / "lviv_large_map.png"
        saved = generate_map_image(
            data, graph, dist, orders, routes, lengths, "mst_approx", output_path=str(out_png)
        )
        raw = Path(saved).read_bytes()
        return len(raw) > 1000 and raw.startswith(PNG_SIGNATURE)


def test_lviv_stress_dataset_fast_solvers():
    """
    >>> test_lviv_stress_dataset_fast_solvers()
    True
    """
    data, error = read_input(str(ROOT / "tests" / "data" / "lviv_stress.json"))
    if error != "" or len(data["trucks"]) != 4 or len(data["orders"]) != 240 or len(data["roads"]) != 600:
        return False

    graph = build_graph(data)
    if len(graph) != 200:
        return False
    dist = create_distance_matrix(graph)
    if not all(not math.isinf(dist[u][v]) for u in dist for v in dist[u]):
        return False

    for solver in (solve_route_nn, solve_route_mst_approx):
        orders, routes, lengths, unassigned = plan_delivery(data, dist, solver)
        if unassigned != []:
            return False
        valid, _ = validate_solution(data, orders, routes, lengths, dist)
        if not valid:
            return False
    return True


if __name__ == "__main__":
    import doctest

    result = doctest.testmod(verbose=True)
    if result.failed > 0:
        sys.exit(1)
