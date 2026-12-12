import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assign import assign_greedy, get_destinations_one_truck, plan_delivery, split_too_heavy
from exact import solve_route_exact
from validator import validate_solution


DIST_ABC = {
    "S": {"S": 0, "A": 3, "B": 2, "C": 8},
    "A": {"S": 3, "A": 0, "B": 1, "C": 5},
    "B": {"S": 2, "A": 1, "B": 0, "C": 6},
    "C": {"S": 8, "A": 5, "B": 6, "C": 0},
}


def test_all_orders_fit_multiple_trucks():
    """
    >>> test_all_orders_fit_multiple_trucks()
    True
    """
    data = {
        "warehouse": "S",
        "trucks": [{"id": 1, "capacity": 10}, {"id": 2, "capacity": 10}],
        "orders": [
            {"id": 1, "destination": "A", "weight": 6},
            {"id": 2, "destination": "B", "weight": 5},
            {"id": 3, "destination": "C", "weight": 4},
        ],
    }
    order_ids, routes, lengths, unassigned = plan_delivery(data, DIST_ABC, solve_route_exact)
    if unassigned != []:
        return False
    valid, _ = validate_solution(data, order_ids, routes, lengths, DIST_ABC)
    return valid


def test_not_all_orders_fit_respects_capacity():
    """
    >>> test_not_all_orders_fit_respects_capacity()
    True
    """
    data = {
        "warehouse": "S",
        "trucks": [{"id": 1, "capacity": 10}],
        "orders": [
            {"id": 1, "destination": "A", "weight": 6},
            {"id": 2, "destination": "B", "weight": 6},
            {"id": 3, "destination": "C", "weight": 3},
        ],
    }
    order_ids, routes, lengths, unassigned = plan_delivery(data, DIST_ABC, solve_route_exact)
    return (
        unassigned == [2]
        and order_ids == {1: [1, 3]}
        and routes[1][0] == "S"
        and routes[1][-1] == "S"
        and sorted(routes[1][1:-1]) == ["A", "C"]
        and lengths[1] == 16
    )


def test_single_truck_all_fit():
    """
    >>> test_single_truck_all_fit()
    True
    """
    data = {
        "warehouse": "S",
        "trucks": [{"id": 1, "capacity": 15}],
        "orders": [
            {"id": 1, "destination": "A", "weight": 5},
            {"id": 2, "destination": "B", "weight": 5},
            {"id": 3, "destination": "C", "weight": 5},
        ],
    }
    order_ids, routes, lengths, unassigned = plan_delivery(data, DIST_ABC, solve_route_exact)
    if unassigned != []:
        return False
    valid, _ = validate_solution(data, order_ids, routes, lengths, DIST_ABC)
    return valid


def test_order_heavier_than_any_truck():
    """
    >>> split_too_heavy([("A", 5), ("B", 25), ("C", 10)], [10, 15])
    ([0, 2], [1])
    >>> test_order_heavier_than_any_truck()
    True
    """
    data = {
        "warehouse": "S",
        "trucks": [{"id": 1, "capacity": 10}, {"id": 2, "capacity": 15}],
        "orders": [
            {"id": 101, "destination": "A", "weight": 5},
            {"id": 102, "destination": "B", "weight": 25},
            {"id": 103, "destination": "C", "weight": 10},
        ],
    }
    order_ids, routes, _, unassigned = plan_delivery(data, DIST_ABC, solve_route_exact)
    if unassigned != [102]:
        return False
    if sorted(oid for oids in order_ids.values() for oid in oids) != [101, 103]:
        return False
    return all(route[0] == "S" and route[-1] == "S" for route in routes.values())


def test_multiple_orders_same_destination_deduplicated():
    """
    >>> get_destinations_one_truck([("B", 2), ("A", 1), ("A", 3)], [0, 1, 2])
    ['A', 'B']
    >>> test_multiple_orders_same_destination_deduplicated()
    True
    """
    data = {
        "warehouse": "S",
        "trucks": [{"id": 1, "capacity": 20}, {"id": 2, "capacity": 10}],
        "orders": [
            {"id": 1, "destination": "A", "weight": 4},
            {"id": 2, "destination": "A", "weight": 5},
            {"id": 3, "destination": "B", "weight": 6},
        ],
    }
    order_ids, routes, lengths, unassigned = plan_delivery(data, DIST_ABC, solve_route_exact)
    if unassigned != []:
        return False
    valid, _ = validate_solution(data, order_ids, routes, lengths, DIST_ABC)
    return valid and routes[2] == ["S", "S"] and lengths[2] == 0


def test_split_too_heavy_with_empty_trucks():
    """
    >>> split_too_heavy([("A", 5), ("B", 10)], [])
    ([], [0, 1])
    >>> assign_greedy([("A", 5)], [0], [])
    ([], [0])
    """


def test_both_greedy_and_clark_wright():
    """
    >>> test_both_greedy_and_clark_wright()
    True
    """
    data = {
        "warehouse": "S",
        "trucks": [{"id": 1, "capacity": 10}, {"id": 2, "capacity": 10}],
        "orders": [
            {"id": 1, "destination": "A", "weight": 6},
            {"id": 2, "destination": "B", "weight": 5},
            {"id": 3, "destination": "C", "weight": 4},
        ],
    }
    for use_cw in (False, True):
        order_ids, routes, lengths, unassigned = plan_delivery(
            data, DIST_ABC, solve_route_exact, using_clark_wright=use_cw
        )
        if unassigned != []:
            return False
        valid, _ = validate_solution(data, order_ids, routes, lengths, DIST_ABC)
        if not valid:
            return False
    return True


if __name__ == "__main__":
    import doctest

    result = doctest.testmod(verbose=True)
    if result.failed > 0:
        sys.exit(1)
