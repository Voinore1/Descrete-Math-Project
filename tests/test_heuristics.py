import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exact import route_length, solve_route_brute, solve_route_heldkarp
from heuristics import solve_route_ant, solve_route_nn

FAST_SOLVERS = [solve_route_nn, solve_route_ant]

EXAMPLE_DIST = {
    "S": {"S": 0, "A": 3, "B": 2, "C": 8},
    "A": {"S": 3, "A": 0, "B": 1, "C": 5},
    "B": {"S": 2, "A": 1, "B": 0, "C": 6},
    "C": {"S": 8, "A": 5, "B": 6, "C": 0},
}

NAMES = ["S", "A", "B", "C", "D", "E", "F", "G"]
ROWS = [
    [0, 4, 7, 9, 8, 5, 9, 11],
    [4, 0, 3, 5, 8, 9, 13, 15],
    [7, 3, 0, 2, 5, 8, 10, 12],
    [9, 5, 2, 0, 4, 7, 8, 10],
    [8, 8, 5, 4, 0, 3, 7, 9],
    [5, 9, 8, 7, 3, 0, 4, 6],
    [9, 13, 10, 8, 7, 4, 0, 2],
    [11, 15, 12, 10, 9, 6, 2, 0],
]
OTHER_DIST = {}
for _i in range(8):
    OTHER_DIST[NAMES[_i]] = {}
    for _j in range(8):
        OTHER_DIST[NAMES[_i]][NAMES[_j]] = ROWS[_i][_j]

COUNTER_DIST = {
    "S": {"S": 0, "A": 1, "B": 6, "C": 1},
    "A": {"S": 1, "A": 0, "B": 5, "C": 2},
    "B": {"S": 6, "A": 5, "B": 0, "C": 7},
    "C": {"S": 1, "A": 2, "B": 7, "C": 0},
}


def make_dist(n_stops, seed):
    """Будує повну симетричну таблицю для складу S і зупинок P0, P1, ...
    Числа різні для різних seed, тому можна перевірити багато варіантів."""
    names = ["S"]
    for i in range(n_stops):
        names.append("P" + str(i))

    dist = {}
    for a in range(len(names)):
        dist[names[a]] = {}
        for b in range(len(names)):
            if a == b:
                dist[names[a]][names[b]] = 0
            else:
                low = min(a, b)
                high = max(a, b)
                dist[names[a]][names[b]] = (low * 37 + high * 91
                                            + seed * 53) % 23 + 1
    return dist, names[1:]


def is_valid_route(dist, depot, stops, route, length):
    """Перевіряє, що маршрут допустимий і довжина пораховано правильно."""
    return (
        route[0] == depot
        and route[-1] == depot
        and sorted(route[1:-1]) == sorted(stops)
        and isinstance(length, (int, float))
        and not isinstance(length, bool)
        and length == route_length(dist, route)
    )


def test_example_length_is_16():
    """
    >>> test_example_length_is_16()
    True
    """
    for solver in FAST_SOLVERS:
        route, length = solver(EXAMPLE_DIST, "S", ["A", "B", "C"])
        if length != 16 or not is_valid_route(EXAMPLE_DIST, "S", ["A", "B", "C"], route, length):
            return False
    return True


def test_no_and_one_stop():
    """
    >>> [solver(EXAMPLE_DIST, "S", []) for solver in FAST_SOLVERS]
    [(['S', 'S'], 0), (['S', 'S'], 0)]
    >>> [solver(EXAMPLE_DIST, "S", ["C"]) for solver in FAST_SOLVERS]
    [(['S', 'C', 'S'], 16), (['S', 'C', 'S'], 16)]
    """


def test_other_example_trucks():
    """
    >>> test_other_example_trucks()
    True
    """
    for solver in FAST_SOLVERS:
        for stops, expected in [(["A", "B", "C", "D"], 21), (["E", "F", "G"], 22)]:
            route, length = solver(OTHER_DIST, "S", stops)
            if not is_valid_route(OTHER_DIST, "S", stops, route, length) or length != expected:
                return False
    return True


def test_routes_are_valid_on_random_tables():
    """
    >>> test_routes_are_valid_on_random_tables()
    True
    """
    for solver in FAST_SOLVERS:
        for n_stops in [2, 5, 8, 11]:
            for seed in range(5):
                dist, stops = make_dist(n_stops, seed)
                route, length = solver(dist, "S", stops)
                if not is_valid_route(dist, "S", stops, route, length):
                    return False
    return True


def test_input_list_is_not_changed():
    """
    >>> test_input_list_is_not_changed()
    True
    """
    for solver in FAST_SOLVERS:
        dist, stops = make_dist(8, 3)
        copy = list(stops)
        solver(dist, "S", stops)
        if stops != copy:
            return False
    return True


def test_nn_and_ant_on_counterexample():
    """
    >>> solve_route_nn(COUNTER_DIST, "S", ["A", "B", "C"])[1]
    16
    >>> solve_route_brute(COUNTER_DIST, "S", ["A", "B", "C"])[1]
    14
    >>> solve_route_ant(COUNTER_DIST, "S", ["A", "B", "C"])[1]
    14
    """


def test_ant_is_not_worse_than_nn():
    """
    >>> test_ant_is_not_worse_than_nn()
    True
    """
    for n_stops in [5, 9, 11]:
        for seed in range(5):
            dist, stops = make_dist(n_stops, seed)
            nn_length = solve_route_nn(dist, "S", stops)[1]
            ant_length = solve_route_ant(dist, "S", stops)[1]
            if ant_length > nn_length:
                return False
    return True


def test_ant_determinism():
    """
    >>> dist8, stops8 = make_dist(8, 7)
    >>> solve_route_ant(dist8, "S", stops8) == solve_route_ant(dist8, "S", stops8)
    True
    """


def test_fast_algorithms_are_not_better_than_optimum():
    """
    >>> test_fast_algorithms_are_not_better_than_optimum()
    True
    """
    for n_stops in [4, 7, 10]:
        for seed in range(5):
            dist, stops = make_dist(n_stops, seed)
            optimum = solve_route_heldkarp(dist, "S", stops)[1]
            for solver in FAST_SOLVERS:
                if solver(dist, "S", stops)[1] < optimum:
                    return False
    return True


def test_fast_algorithms_work_for_20_stops():
    """
    >>> test_fast_algorithms_work_for_20_stops()
    True
    """
    dist, stops = make_dist(20, 2)
    for solver in FAST_SOLVERS:
        route, length = solver(dist, "S", stops)
        if not is_valid_route(dist, "S", stops, route, length):
            return False
    return True


def test_twelve_stops_under_3_seconds():
    """
    >>> test_twelve_stops_under_3_seconds()
    True
    """
    dist, stops = make_dist(12, 7)
    for solver in FAST_SOLVERS:
        start = time.time()
        route, length = solver(dist, "S", stops)
        elapsed = time.time() - start
        if not is_valid_route(dist, "S", stops, route, length) or elapsed >= 3:
            return False
    return True


def test_float_distances_preserve_precision():
    """
    >>> test_float_distances_preserve_precision()
    True
    """
    float_dist = {
        "S": {"S": 0.0, "A": 1.25, "B": 2.75, "C": 3.10},
        "A": {"S": 1.25, "A": 0.0, "B": 1.40, "C": 2.35},
        "B": {"S": 2.75, "A": 1.40, "B": 0.0, "C": 1.65},
        "C": {"S": 3.10, "A": 2.35, "B": 1.65, "C": 0.0},
    }
    stops = ["A", "B", "C"]
    for solver in FAST_SOLVERS:
        route, length = solver(float_dist, "S", stops)
        expected = route_length(float_dist, route)
        if abs(length - expected) >= 1e-9 or abs(length - int(length)) <= 1e-6:
            return False
    return True


if __name__ == "__main__":
    import doctest

    result = doctest.testmod(verbose=True)
    if result.failed > 0:
        sys.exit(1)
