import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from exact import (
    route_length,
    solve_route_brute,
    solve_route_exact,
    solve_route_heldkarp,
)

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


def is_valid_route(dist, depot, stops, route, length):
    """Перевіряє, що маршрут допустимий і довжина пораховано правильно."""
    return (
        route[0] == depot
        and route[-1] == depot
        and sorted(route[1:-1]) == sorted(stops)
        and length == route_length(dist, route)
    )


def raises_value_error(solver, dist, depot, stops):
    """Повертає True, якщо solver зупинився з ValueError."""
    try:
        solver(dist, depot, stops)
    except ValueError:
        return True
    return False


def test_example_length_is_16():
    """
    >>> test_example_length_is_16()
    True
    """
    for solver in ALL_SOLVERS:
        route, length = solver(EXAMPLE_DIST, "S", ["A", "B", "C"])
        if length != 16 or not is_valid_route(EXAMPLE_DIST, "S", ["A", "B", "C"], route, length):
            return False
    return True


def test_no_stops():
    """
    >>> [solver(EXAMPLE_DIST, "S", []) for solver in ALL_SOLVERS]
    [(['S', 'S'], 0), (['S', 'S'], 0), (['S', 'S'], 0)]
    """


def test_one_stop():
    """
    >>> [solver(EXAMPLE_DIST, "S", ["C"]) for solver in ALL_SOLVERS]
    [(['S', 'C', 'S'], 16), (['S', 'C', 'S'], 16), (['S', 'C', 'S'], 16)]
    """


def test_brute_and_heldkarp_give_same_length():
    """
    >>> test_brute_and_heldkarp_give_same_length()
    True
    """
    # Маршрути можуть відрізнятись (оптимальних буває кілька),
    # тому порівнюємо тільки довжини.
    for n_stops in range(1, 8):
        for seed in range(10):
            dist, stops = make_dist(n_stops, seed)
            route1, length1 = solve_route_brute(dist, "S", stops)
            route2, length2 = solve_route_heldkarp(dist, "S", stops)
            if length1 != length2:
                return False
            if not is_valid_route(dist, "S", stops, route1, length1):
                return False
            if not is_valid_route(dist, "S", stops, route2, length2):
                return False
    return True


def test_exact_works_for_9_stops():
    """
    >>> test_exact_works_for_9_stops()
    True
    """
    dist, stops = make_dist(9, 1)
    route, length = solve_route_exact(dist, "S", stops)
    return (
        is_valid_route(dist, "S", stops, route, length)
        and length == solve_route_heldkarp(dist, "S", stops)[1]
    )


def test_limits_reject_too_many_stops():
    """
    >>> dist9, stops9 = make_dist(9, 0)
    >>> raises_value_error(solve_route_brute, dist9, "S", stops9)
    True
    >>> dist13, stops13 = make_dist(13, 0)
    >>> raises_value_error(solve_route_heldkarp, dist13, "S", stops13)
    True
    >>> raises_value_error(solve_route_exact, dist13, "S", stops13)
    True
    """


def test_twelve_stops_under_3_seconds():
    """
    >>> test_twelve_stops_under_3_seconds()
    True
    """
    dist, stops = make_dist(12, 7)
    start = time.time()
    route, length = solve_route_exact(dist, "S", stops)
    elapsed = time.time() - start
    return is_valid_route(dist, "S", stops, route, length) and elapsed < 3


if __name__ == "__main__":
    import doctest

    result = doctest.testmod(verbose=True)
    if result.failed > 0:
        sys.exit(1)
