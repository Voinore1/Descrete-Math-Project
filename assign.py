"""Розподіл товару по вантажівках"""

Order = tuple[str, float]


def split_too_heavy(
    orders: list[Order],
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
    for i, order in enumerate(orders):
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
    >>> assign_greedy([("A", 5), ("B", 20), ("C", 10)], [0, 2], [10, 15])
    ([[2], [0]], [])
    >>> assign_greedy([("A", 6), ("B", 6), ("C", 1)], [0, 1, 2], [10])
    ([[0, 2]], [1])
    """
    sorted_orders_ind = sorted(
        orders_ind, key=lambda ind: all_orders[ind][1], reverse=True
    )

    load_caps = [0] * len(truck_capacities)
    truck_loads = [[] for _ in truck_capacities]
    failed_loads = []

    for i in sorted_orders_ind:
        is_placed = False
        for j, max_truck_cap in enumerate(truck_capacities):
            if all_orders[i][1] + load_caps[j] <= max_truck_cap:
                load_caps[j] += all_orders[i][1]
                truck_loads[j].append(i)
                is_placed = True
                break
        if not is_placed:
            failed_loads.append(i)

    return (truck_loads, failed_loads)


def plan_delivery():
    pass


if __name__ == "__main__":
    import doctest

    print(doctest.testmod())
