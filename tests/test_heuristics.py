import time

from exact import route_length, solve_route_brute, solve_route_heldkarp
from heuristics import solve_route_nn, solve_route_ant

FAST_SOLVERS = [solve_route_nn, solve_route_ant]

# Приклад з угоди команди: після Дейкстри з доріг S-A=4, S-B=2, A-B=1,
# A-C=5, B-C=8 виходить така повна таблиця відстаней.
EXAMPLE_DIST = {
    "S": {"S": 0, "A": 3, "B": 2, "C": 8},
    "A": {"S": 3, "A": 0, "B": 1, "C": 5},
    "B": {"S": 2, "A": 1, "B": 0, "C": 6},
    "C": {"S": 8, "A": 5, "B": 6, "C": 0},
}

_NAMES = ["S", "A", "B", "C", "D", "E", "F", "G"]
_ROWS = [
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
    OTHER_DIST[_NAMES[_i]] = {}
    for _j in range(8):
        OTHER_DIST[_NAMES[_i]][_NAMES[_j]] = _ROWS[_i][_j]

# Контрприклад: точки на сітці S=(0,0), A=(1,0), B=(1,5), C=(-1,0),
# відстань манхеттенська. nn дає 16, оптимум 14.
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


def check_route(dist, depot, stops, route, length):
    """Перевіряє, що маршрут допустимий і довжина пораховано правильно."""
    assert route[0] == depot
    assert route[-1] == depot
    assert sorted(route[1:-1]) == sorted(stops)   # кожна зупинка рівно раз
    assert isinstance(length, int)
    assert length == route_length(dist, route)


def test_example_length_is_16():
    for solver in FAST_SOLVERS:
        route, length = solver(EXAMPLE_DIST, "S", ["A", "B", "C"])
        assert length == 16
        check_route(EXAMPLE_DIST, "S", ["A", "B", "C"], route, length)


def test_no_stops():
    for solver in FAST_SOLVERS:
        assert solver(EXAMPLE_DIST, "S", []) == (["S", "S"], 0)


def test_one_stop():
    for solver in FAST_SOLVERS:
        assert solver(EXAMPLE_DIST, "S", ["C"]) == (["S", "C", "S"], 16)


def test_other_example_trucks():
    # оптимальні довжини 21 і 22.
    for solver in FAST_SOLVERS:
        for stops, expected in [(["A", "B", "C", "D"], 21), (["E", "F", "G"], 22)]:
            route, length = solver(OTHER_DIST, "S", stops)
            check_route(OTHER_DIST, "S", stops, route, length)
            assert length == expected


def test_routes_are_valid_on_random_tables():
    for solver in FAST_SOLVERS:
        for n_stops in [2, 5, 8, 11]:
            for seed in range(5):
                dist, stops = make_dist(n_stops, seed)
                route, length = solver(dist, "S", stops)
                check_route(dist, "S", stops, route, length)


def test_input_list_is_not_changed():
    for solver in FAST_SOLVERS:
        dist, stops = make_dist(8, 3)
        copy = list(stops)
        solver(dist, "S", stops)
        assert stops == copy


def test_nn_is_not_exact():
    # Контрприклад: nn помиляється, оптимум коротший.
    stops = ["A", "B", "C"]
    assert solve_route_nn(COUNTER_DIST, "S", stops)[1] == 16
    assert solve_route_brute(COUNTER_DIST, "S", stops)[1] == 14


def test_ant_finds_optimum_on_counterexample():
    stops = ["A", "B", "C"]
    assert solve_route_ant(COUNTER_DIST, "S", stops)[1] == 14


def test_ant_is_not_worse_than_nn():
    for n_stops in [5, 9, 11]:
        for seed in range(5):
            dist, stops = make_dist(n_stops, seed)
            nn_length = solve_route_nn(dist, "S", stops)[1]
            ant_length = solve_route_ant(dist, "S", stops)[1]
            assert ant_length <= nn_length


def test_ant_gives_same_result_every_time():
    dist, stops = make_dist(8, 7)
    assert solve_route_ant(dist, "S", stops) == solve_route_ant(dist, "S", stops)


def test_fast_algorithms_are_not_better_than_optimum():
    # Евристика не може бути коротшою за точний розв'язок.
    for n_stops in [4, 7, 10]:
        for seed in range(5):
            dist, stops = make_dist(n_stops, seed)
            optimum = solve_route_heldkarp(dist, "S", stops)[1]
            for solver in FAST_SOLVERS:
                assert solver(dist, "S", stops)[1] >= optimum


def test_fast_algorithms_work_for_20_stops():
    # Точні алгоритми тут зупинилися б з ValueError, а швидкі працюють.
    dist, stops = make_dist(20, 2)
    for solver in FAST_SOLVERS:
        route, length = solver(dist, "S", stops)
        check_route(dist, "S", stops, route, length)


def test_twelve_stops_under_3_seconds():
    dist, stops = make_dist(12, 7)
    for solver in FAST_SOLVERS:
        start = time.time()
        route, length = solver(dist, "S", stops)
        elapsed = time.time() - start
        check_route(dist, "S", stops, route, length)
        assert elapsed < 3
