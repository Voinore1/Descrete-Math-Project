import sys
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark import format_table, generate_metric_dist, run_benchmark
from exact import route_length, solve_route_exact
from mst import (
    lower_bound,
    one_tree_lower_bound,
    prim_mst,
    solve_route_mst_approx,
)

EXAMPLE_DIST = {
    "S": {"S": 0, "A": 3, "B": 2, "C": 8},
    "A": {"S": 3, "A": 0, "B": 1, "C": 5},
    "B": {"S": 2, "A": 1, "B": 0, "C": 6},
    "C": {"S": 8, "A": 5, "B": 6, "C": 0},
}

GUIDE_8_DIST = {
    "S": {"S": 0, "A": 4, "B": 7, "C": 9, "D": 8, "E": 5, "F": 9, "G": 11},
    "A": {"S": 4, "A": 0, "B": 3, "C": 5, "D": 8, "E": 9, "F": 13, "G": 15},
    "B": {"S": 7, "A": 3, "B": 0, "C": 2, "D": 5, "E": 8, "F": 10, "G": 12},
    "C": {"S": 9, "A": 5, "B": 2, "C": 0, "D": 4, "E": 7, "F": 8, "G": 10},
    "D": {"S": 8, "A": 8, "B": 5, "C": 4, "D": 0, "E": 3, "F": 7, "G": 9},
    "E": {"S": 5, "A": 9, "B": 8, "C": 7, "D": 3, "E": 0, "F": 4, "G": 6},
    "F": {"S": 9, "A": 13, "B": 10, "C": 8, "D": 7, "E": 4, "F": 0, "G": 2},
    "G": {"S": 11, "A": 15, "B": 12, "C": 10, "D": 9, "E": 6, "F": 2, "G": 0},
}


def make_nonmetric_dist(n_stops, seed):
    """Будує повну симетричну таблицю без гарантії нерівності трикутника."""
    names = ["S"] + [f"P{i}" for i in range(n_stops)]
    dist = {}
    for a in range(len(names)):
        dist[names[a]] = {}
        for b in range(len(names)):
            if a == b:
                dist[names[a]][names[b]] = 0
            else:
                low, high = min(a, b), max(a, b)
                dist[names[a]][names[b]] = (low * 37 + high * 91 + seed * 53) % 23 + 1
    return dist, names[1:]


def kruskal_mst_weight(dist, vertices):
    """Незалежна еталонна реалізація MST через алгоритм Краскала й Union-Find."""
    nodes = list(dict.fromkeys(vertices))
    if len(nodes) <= 1:
        return 0

    parent = {v: v for v in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    all_edges = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u, v = nodes[i], nodes[j]
            all_edges.append((dist[u][v], u, v))
    all_edges.sort()

    total = 0
    picked = 0
    for weight, u, v in all_edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            total += weight
            picked += 1
            if picked == len(nodes) - 1:
                break
    return total


def is_valid_spanning_tree(dist, vertices, edges, total_weight):
    """Перевіряє, що edges утворюють зв'язне остовне дерево з коректною вагою."""
    nodes = list(dict.fromkeys(vertices))
    if len(nodes) <= 1:
        return edges == [] and total_weight == 0

    if len(edges) != len(nodes) - 1:
        return False

    adj = {v: [] for v in nodes}
    weight_sum = 0
    for u, v, w in edges:
        if u == v or u not in adj or v not in adj or w != dist[u][v]:
            return False
        adj[u].append(v)
        adj[v].append(u)
        weight_sum += w

    if weight_sum != total_weight:
        return False

    visited = {nodes[0]}
    queue = deque([nodes[0]])
    while queue:
        cur = queue.popleft()
        for nxt in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited == set(nodes)


def raises_value_error(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def test_example_mst_and_bounds():
    """
    >>> test_example_mst_and_bounds()
    True
    >>> lower_bound(EXAMPLE_DIST, "S", ["A", "B", "C"])
    8
    >>> one_tree_lower_bound(EXAMPLE_DIST, "S", ["A", "B", "C"])
    11
    """
    edges, weight = prim_mst(EXAMPLE_DIST, ["S", "A", "B", "C"])
    if not is_valid_spanning_tree(EXAMPLE_DIST, ["S", "A", "B", "C"], edges, weight) or weight != 8:
        return False
    route, length = solve_route_mst_approx(EXAMPLE_DIST, "S", ["A", "B", "C"])
    return (
        route[0] == "S"
        and route[-1] == "S"
        and sorted(route[1:-1]) == ["A", "B", "C"]
        and length == route_length(EXAMPLE_DIST, route)
        and length == 16
    )


def test_guide_8_vertex_example():
    """
    >>> lower_bound(GUIDE_8_DIST, "S", ["A", "B", "C", "D"])
    13
    >>> one_tree_lower_bound(GUIDE_8_DIST, "S", ["A", "B", "C", "D"])
    20
    >>> 21 <= solve_route_mst_approx(GUIDE_8_DIST, "S", ["A", "B", "C", "D"])[1] <= 26
    True
    >>> lower_bound(GUIDE_8_DIST, "S", ["E", "F", "G"])
    11
    >>> one_tree_lower_bound(GUIDE_8_DIST, "S", ["E", "F", "G"])
    20
    >>> 22 <= solve_route_mst_approx(GUIDE_8_DIST, "S", ["E", "F", "G"])[1] <= 22
    True
    """


def test_empty_and_single_stop():
    """
    >>> prim_mst(EXAMPLE_DIST, [])
    ([], 0)
    >>> prim_mst(EXAMPLE_DIST, ["S"])
    ([], 0)
    >>> lower_bound(EXAMPLE_DIST, "S", [])
    0
    >>> one_tree_lower_bound(EXAMPLE_DIST, "S", [])
    0
    >>> solve_route_mst_approx(EXAMPLE_DIST, "S", [])
    (['S', 'S'], 0)
    >>> lower_bound(EXAMPLE_DIST, "S", ["C"])
    8
    >>> one_tree_lower_bound(EXAMPLE_DIST, "S", ["C"])
    16
    >>> solve_route_mst_approx(EXAMPLE_DIST, "S", ["C"])
    (['S', 'C', 'S'], 16)
    >>> lower_bound(EXAMPLE_DIST, ["S", "A", "B", "C"])
    8
    """


def test_prim_matches_kruskal_on_many_graphs():
    """
    >>> test_prim_matches_kruskal_on_many_graphs()
    True
    """
    for n_stops in range(2, 14):
        for seed in range(2):
            dist_metric, _, stops_metric = generate_metric_dist(n_stops, seed=seed)
            verts = ["S"] + stops_metric
            edges, weight = prim_mst(dist_metric, verts)
            if not is_valid_spanning_tree(dist_metric, verts, edges, weight):
                return False
            if weight != kruskal_mst_weight(dist_metric, verts):
                return False

            dist_raw, stops_raw = make_nonmetric_dist(n_stops, seed=seed)
            verts_raw = ["S"] + stops_raw
            edges_raw, weight_raw = prim_mst(dist_raw, verts_raw)
            if not is_valid_spanning_tree(dist_raw, verts_raw, edges_raw, weight_raw):
                return False
            if weight_raw != kruskal_mst_weight(dist_raw, verts_raw):
                return False
    return True


def test_lower_bound_never_exceeds_exact():
    """
    >>> test_lower_bound_never_exceeds_exact()
    True
    """
    for n_stops in range(1, 8):
        for seed in range(4):
            dist_m, depot_m, stops_m = generate_metric_dist(n_stops, seed=seed)
            _, exact_len_m = solve_route_exact(dist_m, depot_m, stops_m)
            lb_m = lower_bound(dist_m, depot_m, stops_m)
            ot_m = one_tree_lower_bound(dist_m, depot_m, stops_m)
            if not (lb_m <= ot_m <= exact_len_m):
                return False

            dist_r, stops_r = make_nonmetric_dist(n_stops, seed=seed)
            _, exact_len_r = solve_route_exact(dist_r, "S", stops_r)
            lb_r = lower_bound(dist_r, "S", stops_r)
            ot_r = one_tree_lower_bound(dist_r, "S", stops_r)
            if not (lb_r <= ot_r <= exact_len_r):
                return False
    return True


def test_mst_approx_valid_and_within_2x_on_metric():
    """
    >>> test_mst_approx_valid_and_within_2x_on_metric()
    True
    """
    for n_stops in range(1, 11):
        for seed in range(4):
            dist, depot, stops = generate_metric_dist(n_stops, seed=seed)
            route, approx_len = solve_route_mst_approx(dist, depot, stops)
            if route[0] != depot or route[-1] != depot:
                return False
            if sorted(route[1:-1]) != sorted(stops):
                return False
            if approx_len != route_length(dist, route):
                return False

            lb = lower_bound(dist, depot, stops)
            if approx_len > 2 * lb:
                return False
            if n_stops <= 8:
                _, exact_len = solve_route_exact(dist, depot, stops)
                if not (exact_len <= approx_len <= 2 * exact_len):
                    return False
    return True


def test_does_not_mutate_inputs():
    """
    >>> stops = ["C", "A", "B"]
    >>> original = list(stops)
    >>> _ = prim_mst(EXAMPLE_DIST, stops)
    >>> _ = lower_bound(EXAMPLE_DIST, "S", stops)
    >>> _ = one_tree_lower_bound(EXAMPLE_DIST, "S", stops)
    >>> _ = solve_route_mst_approx(EXAMPLE_DIST, "S", stops)
    >>> stops == original
    True
    """


def test_duplicate_stops_handled_cleanly():
    """
    >>> lower_bound(EXAMPLE_DIST, "S", ["A", "S", "B", "A", "C"])
    8
    >>> one_tree_lower_bound(EXAMPLE_DIST, "S", ["A", "S", "B", "A", "C"])
    11
    >>> route, length = solve_route_mst_approx(EXAMPLE_DIST, "S", ["A", "S", "B", "A", "C"])
    >>> sorted(route[1:-1])
    ['A', 'B', 'C']
    >>> length == route_length(EXAMPLE_DIST, route)
    True
    """


def test_invalid_inputs_raise_value_error():
    """
    >>> raises_value_error(prim_mst, EXAMPLE_DIST, ["S", "UNKNOWN"])
    True
    >>> raises_value_error(lower_bound, EXAMPLE_DIST, "UNKNOWN", ["A"])
    True
    >>> raises_value_error(lower_bound, EXAMPLE_DIST, "S")
    True
    >>> bad_none = {"S": {"S": 0, "A": None}, "A": {"S": None, "A": 0}}
    >>> raises_value_error(prim_mst, bad_none, ["S", "A"])
    True
    >>> bad_inf = {"S": {"S": 0, "A": float("inf")}, "A": {"S": float("inf"), "A": 0}}
    >>> raises_value_error(prim_mst, bad_inf, ["S", "A"])
    True
    >>> bad_neg = {"S": {"S": 0, "A": -3}, "A": {"S": -3, "A": 0}}
    >>> raises_value_error(prim_mst, bad_neg, ["S", "A"])
    True
    """


def test_benchmark_smoke_and_invariants():
    """
    >>> test_benchmark_smoke_and_invariants()
    True
    """
    results = run_benchmark(sizes=[4, 5], trials=1, seed=7)
    if len(results) != 2:
        return False
    for row in results:
        if not (row["mst_lb_len"] <= row["one_tree_lb_len"] <= row["exact_len"]):
            return False
        if not (row["exact_len"] <= row["mst_approx_len"] <= 2 * row["mst_lb_len"]):
            return False

    table = format_table(results)
    return "Прім MST" in table and "Хелд-Карп" in table


if __name__ == "__main__":
    import doctest

    result = doctest.testmod(verbose=True)
    if result.failed > 0:
        sys.exit(1)
