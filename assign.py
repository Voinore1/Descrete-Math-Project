"""Розподіл товару по вантажівках"""

from exact import solve_route_exact

Order = tuple[str, float]
# кожне замовлення (пункт призначення, вага)


def split_too_heavy(
    all_orders: list[Order],
    truck_capacities: list[float],
) -> tuple[list[int], list[int]]:
    """
    Ділить замовлення на ті, що можна відвезти, і занадто важкі
    (важчі за найбільшу вантажівку). Повертає два списки індексів замовлень.

    >>> split_too_heavy([("A", 5), ("B", 20), ("C", 10)], [10, 15])
    ([0, 2], [1])
    >>> split_too_heavy([("A", 15)], [10, 15])
    ([0], [])
    """
    max_cap = max(truck_capacities)
    okay_orders_ind = []
    too_heavy_orders_ind = []
    for i, order in enumerate(all_orders):
        if order[1] <= max_cap:
            okay_orders_ind.append(i)
        else:
            too_heavy_orders_ind.append(i)
    return (okay_orders_ind, too_heavy_orders_ind)


def assign_greedy(
    all_orders: list[Order], orders_ind: list[int], truck_capacities: list[float]
) -> tuple[list[list[int]], list[int]]:
    """
    Жадібний розподіл замовлень по вантажівках.
    Повертає (groups, failed_loads): groups[j] це індекси замовлень
    вантажівки j, failed_loads це індекси замовлень, які нікуди не влізли.

    >>> assign_greedy([("A", 5), ("B", 20), ("C", 10)], [0, 2], [10, 15])
    ([[2], [0]], [])
    >>> assign_greedy([("A", 6), ("B", 6), ("C", 1)], [0, 1, 2], [10])
    ([[0, 2]], [1])
    """
    sorted_orders_ind = sorted(
        orders_ind, key=lambda ind: all_orders[ind][1], reverse=True
    )

    load_caps = [0] * len(truck_capacities)
    group = [[] for _ in truck_capacities]
    failed_loads = []

    for i in sorted_orders_ind:
        is_placed = False
        for j, max_truck_cap in enumerate(truck_capacities):
            if all_orders[i][1] + load_caps[j] <= max_truck_cap:
                load_caps[j] += all_orders[i][1]
                group[j].append(i)
                is_placed = True
                break
        if not is_placed:
            failed_loads.append(i)

    return (group, failed_loads)


def get_destinations_one_truck(all_orders: list[Order], group: list[int]) -> list[str]:
    """
    Повертає відсортовані адреси, куди має заїхати одна вантажівка, щоб доставити
    замовлення зі своєї групи. Якщо кілька замовлень їдуть в одну адресу,
    вона записується лише раз. Склад у список не входить.

    group: індекси замовлень цієї вантажівки (один елемент із groups).

    >>> get_destinations_one_truck([("B", 2), ("A", 1), ("A", 3)], [0, 1, 2])
    ['A', 'B']
    >>> get_destinations_one_truck([("A", 1), ("B", 2)], [1])
    ['B']
    >>> get_destinations_one_truck([("A", 1)], [])
    []
    """
    destinations = set()
    for ind in group:
        destinations.add(all_orders[ind][0])
    return sorted(destinations)

# def total_length(route_lengths: dict[int, float]) -> float:
#     """
#     Сума довжин маршрутів усіх вантажівок.

#     >>> total_length({1: 6, 2: 4})
#     10
#     >>> total_length({})
#     0
#     """
#     pass


def plan_delivery(data, dist, solver, max_stops=None):
    pass


if __name__ == "__main__":
    import doctest

    print(doctest.testmod())
