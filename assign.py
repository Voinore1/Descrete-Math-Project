"""Розподіл товару по вантажівках"""

from collections.abc import Callable
from exact import solve_route_exact

Order = tuple[str, int | float]
# кожне замовлення (пункт призначення, вага)
Dist = dict[str, dict[str, float]]
RouteBuilder = Callable[[Dist, str, list[str]], tuple[list[str], float]]
# function that builds route, will be solve_route_exact for doctest


def split_too_heavy(
    all_orders: list[Order],
    truck_capacities: list[int | float],
) -> tuple[list[int], list[int]]:
    """
    Ділить замовлення на ті, що можна відвезти, і занадто важкі
    (важчі за найбільшу вантажівку). Повертає два списки індексів замовлень.

    >>> split_too_heavy([("A", 5), ("B", 20), ("C", 10)], [10, 15])
    ([0, 2], [1])
    >>> split_too_heavy([("A", 15)], [10, 15])
    ([0], [])
    """
    if not truck_capacities:
        return ([], list(range(len(all_orders))))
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
    all_orders: list[Order], orders_ind: list[int], truck_capacities: list[int | float]
) -> tuple[list[list[int]], list[int]]:
    """
    Жадібний розподіл замовлень по вантажівках за вагою.
    Не є оптимальним.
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
    orders_per_truck = [[] for _ in truck_capacities]
    failed_loads = []

    for i in sorted_orders_ind:
        is_placed = False
        for j, max_truck_cap in enumerate(truck_capacities):
            if all_orders[i][1] + load_caps[j] <= max_truck_cap:
                load_caps[j] += all_orders[i][1]
                orders_per_truck[j].append(i)
                is_placed = True
                break
        if not is_placed:
            failed_loads.append(i)

    return (orders_per_truck, failed_loads)


def get_destinations_one_truck(all_orders: list[Order], order_per_truck: list[int]) -> list[str]:
    """
    Повертає відсортовані адреси, куди має заїхати одна вантажівка, щоб доставити
    замовлення зі своєї групи. Якщо кілька замовлень їдуть в одну адресу,
    вона записується лише раз. Склад у список не входить.

    order_per_truck: індекси замовлень цієї вантажівки (один елемент із groups).

    >>> get_destinations_one_truck([("B", 2), ("A", 1), ("A", 3)], [0, 1, 2])
    ['A', 'B']
    >>> get_destinations_one_truck([("A", 1), ("B", 2)], [1])
    ['B']
    >>> get_destinations_one_truck([("A", 1)], [])
    []
    """
    destinations = set()
    for ind in order_per_truck:
        destinations.add(all_orders[ind][0])
    return sorted(destinations)


def plan_delivery(
    data: dict,
    dist: Dist,
    build_route: RouteBuilder
) -> tuple[dict[int, list[int]], dict[int, list[str]], dict[int, float], list[int]]:
    """
    Розподіляє замовлення по вантажівках і будує маршрут кожної вантажівки.

    param data: вхідні дані (результат read_input): склад, вантажівки, замовлення.
    param dist: повна таблиця найкоротших відстаней між усіма пунктами.
    param build_route: функція, що будує маршрут для однієї вантажівки
        (наприклад, solve_route_exact).

    returns: чотири значення:
        truck_order_ids (id вантажівки: id її замовлень),
        truck_routes (id вантажівки: маршрут від складу до складу),
        truck_lengths (id вантажівки: довжина маршруту),
        unassigned_orders_id (id замовлень, які не влізли в жодну вантажівку).

    >>> dist = {
    ...     "S": {"S": 0, "A": 3, "B": 2, "C": 8},
    ...     "A": {"S": 3, "A": 0, "B": 1, "C": 5},
    ...     "B": {"S": 2, "A": 1, "B": 0, "C": 6},
    ...     "C": {"S": 8, "A": 5, "B": 6, "C": 0},
    ... }
    >>> data = {
    ...     "warehouse": "S",
    ...     "trucks": [{"id": 1, "capacity": 10}, {"id": 2, "capacity": 10}],
    ...     "orders": [
    ...         {"id": 1, "destination": "A", "weight": 6},
    ...         {"id": 2, "destination": "B", "weight": 5},
    ...         {"id": 3, "destination": "C", "weight": 4},
    ...     ],
    ... }
    >>> plan_delivery(data, dist, solve_route_exact)[1:3]
    ({1: ['S', 'A', 'C', 'S'], 2: ['S', 'B', 'S']}, {1: 16, 2: 4})

    >>> data["orders"] = [{"id": 7, "destination": "B", "weight": 20}]
    >>> plan_delivery(data, dist, solve_route_exact)[3]
    [7]
    """
    ### get data what I need
    warehouse = data["warehouse"]
    # agreed that there is one warehouse
    all_orders = [(order["destination"], order["weight"]) for order in data["orders"]]
    truck_capacities = [truck["capacity"] for truck in data["trucks"]]

    okay_orders_ind, too_heavy_orders_ind = split_too_heavy(all_orders, truck_capacities)
    orders_per_truck, failed_loads = assign_greedy(all_orders, okay_orders_ind, truck_capacities)

    truck_order_ids = {}
    truck_routes = {}
    truck_lengths = {}

    for i, truck in enumerate(data["trucks"]):
        order_per_truck = orders_per_truck[i]
        destinations = get_destinations_one_truck(all_orders, order_per_truck)
        route_lst, route_length = build_route(dist, warehouse, destinations)
        # route - list of strs назви пунктів у порядку проїзду (first and last strs are warehouse)
        # route_length - length of the whole route

        truck_order_ids[truck["id"]] = [data["orders"][ind]["id"] for ind in order_per_truck]
        truck_routes[truck["id"]] = route_lst
        truck_lengths[truck["id"]] = route_length
    unassigned_orders_id = [data["orders"][ind]["id"] for ind in failed_loads + too_heavy_orders_ind]
    return (truck_order_ids, truck_routes, truck_lengths, unassigned_orders_id)


if __name__ == "__main__":
    import doctest

    print(doctest.testmod())
