import time

from exact import (
    route_length,
    solve_route_brute,
    solve_route_exact,
    solve_route_heldkarp,
)

# Приклад з угоди команди: після Дейкстри з доріг S-A=4, S-B=2, A-B=1,
# A-C=5, B-C=8 виходить така повна таблиця відстаней.
EXAMPLE_DIST = {
    "S": {"S": 0, "A": 3, "B": 2, "C": 8},
    "A": {"S": 3, "A": 0, "B": 1, "C": 5},
    "B": {"S": 2, "A": 1, "B": 0, "C": 6},
    "C": {"S": 8, "A": 5, "B": 6, "C": 0},
}

ALL_SOLVERS = [solve_route_brute, solve_route_heldkarp, solve_route_exact]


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
    assert length == route_length(dist, route)


def raises_value_error(solver, dist, depot, stops):
    """Повертає True, якщо solver зупинився з ValueError."""
    try:
        solver(dist, depot, stops)
    except ValueError:
        return True
    return False


def test_example_length_is_16():
    for solver in ALL_SOLVERS:
        route, length = solver(EXAMPLE_DIST, "S", ["A", "B", "C"])
        assert length == 16
        check_route(EXAMPLE_DIST, "S", ["A", "B", "C"], route, length)


def test_no_stops():
    for solver in ALL_SOLVERS:
        assert solver(EXAMPLE_DIST, "S", []) == (["S", "S"], 0)


def test_one_stop():
    for solver in ALL_SOLVERS:
        assert solver(EXAMPLE_DIST, "S", ["C"]) == (["S", "C", "S"], 16)


def test_brute_and_heldkarp_give_same_length():
    # Маршрути можуть відрізнятись (оптимальних буває кілька),
    # тому порівнюємо тільки довжини.
    for n_stops in range(1, 8):
        for seed in range(10):
            dist, stops = make_dist(n_stops, seed)
            route1, length1 = solve_route_brute(dist, "S", stops)
            route2, length2 = solve_route_heldkarp(dist, "S", stops)
            assert length1 == length2
            check_route(dist, "S", stops, route1, length1)
            check_route(dist, "S", stops, route2, length2)


def test_exact_works_for_9_stops():
    dist, stops = make_dist(9, 1)
    route, length = solve_route_exact(dist, "S", stops)
    check_route(dist, "S", stops, route, length)
    assert length == solve_route_heldkarp(dist, "S", stops)[1]


def test_brute_rejects_more_than_8_stops():
    dist, stops = make_dist(9, 0)
    assert raises_value_error(solve_route_brute, dist, "S", stops)


def test_heldkarp_rejects_more_than_12_stops():
    dist, stops = make_dist(13, 0)
    assert raises_value_error(solve_route_heldkarp, dist, "S", stops)


def test_exact_rejects_more_than_12_stops():
    dist, stops = make_dist(13, 0)
    assert raises_value_error(solve_route_exact, dist, "S", stops)


def test_twelve_stops_under_3_seconds():
    dist, stops = make_dist(12, 7)
    start = time.time()
    route, length = solve_route_exact(dist, "S", stops)
    elapsed = time.time() - start
    check_route(dist, "S", stops, route, length)
    assert elapsed < 3
