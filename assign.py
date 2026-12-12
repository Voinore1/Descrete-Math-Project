"""Розподіл товару по вантажівках"""

from collections.abc import Callable
from exact import solve_route_exact

Order = tuple[str, int]
# кожне замовлення (пункт призначення, вага)
Dist = dict[str, dict[str, float]]
RouteBuilder = Callable[[Dist, str, list[str]], tuple[list[str], float]]
# function that builds route, will be solve_route_exact for doctest


def split_too_heavy(
    all_orders: list[Order],
    truck_capacities: list[int],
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
    all_orders: list[Order], orders_ind: list[int], truck_capacities: list[int]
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


######### clark-wright algo


def build_indexed_data(
    dist: Dist,
    warehouse: str,
    all_orders: list[Order],
    orders_ind: list[int],
) -> tuple[list[list[float]], list[int]]:
    """
    Переводить словник відстаней та замовлення у прості списки за індексами:
    Індекс 0 — склад, індекси 1..k — пункти призначення для кожного замовлення з orders_ind

    Повертає (dist_matrix, weights):
    dist_matrix[u][v]: відстань між точкою u та точкою v
    weights[u]: вага замовлення u
        weights[0] = 0
    """

    points_names = [warehouse] + [all_orders[ind][0] for ind in orders_ind]
    weights = [0] + [all_orders[ind][1] for ind in orders_ind]

    n = len(points_names)
    dist_matrix = []
    for u in range(n):
        row = []
        for v in range(n):
            curr_d = dist[points_names[u]][points_names[v]]
            row.append(curr_d)
        dist_matrix.append(row)
    return (dist_matrix, weights)


def calc_savings(dist_matrix: list[list[float]]) -> list[tuple[float, int, int]]:
    """
    Повертає список економій на маршруті
    """
    savings = []
    n = len(dist_matrix)
    for i in range(1, n):
        for j in range(i + 1, n):
            s = dist_matrix[0][i] + dist_matrix[0][j] - dist_matrix[i][j]
            savings.append((s, i, j))
    return sorted(savings, reverse=True)


def assign_groups_greedy(
    group_weights: list[int], truck_capacities: list[int]
) -> tuple[list[list[int]], list[int]]:
    """
    Розподіл груп по вантажівках за вагою
    >>> assign_groups_greedy([6, 4, 10], [10, 10])
    ([[2], [0, 1]], [])
    >>> assign_groups_greedy([6, 6, 8], [10, 10])
    ([[2], [0]], [1])
    """
    groups_ind = list(range(len(group_weights)))
    sorted_groups_ind = sorted(groups_ind, key=lambda i: group_weights[i], reverse=True)
    # group inds sorted by weight

    load_caps = [0] * len(truck_capacities)
    orders_per_truck = [[] for _ in truck_capacities]
    failed_loads = []

    for i in sorted_groups_ind:
        is_placed = False
        for j, max_truck_cap in enumerate(truck_capacities):
            if group_weights[i] + load_caps[j] <= max_truck_cap:
                load_caps[j] += group_weights[i]
                orders_per_truck[j].append(i)
                is_placed = True
                break
        if not is_placed:
            failed_loads.append(i)

    return (orders_per_truck, failed_loads)


def can_fit_trucks(
    group_weights: list[int],
    truck_capacities: list[int],
) -> bool:
    """
    Перевірка чи можемо розподілити товариз груп по вантажівках
    Використовує assign_greedy
    """
    _, failed_loads = assign_groups_greedy(group_weights, truck_capacities)
    return not failed_loads


def find_route(v: int, routes: list[list[int]]) -> int:
    """
    Повертає індекс групи шляху в якій знаходиться замовлення v.
    Якщо замовлення не розподілено, то повертає -1
    """
    for ind_route, one_route in enumerate(routes):
        if v in one_route:
            return ind_route
    return -1


def check_is_end_point(v: int, route_ind: int, routes: list[list[int]]) -> int:
    """
    Повертає 1 якщо v на початку маршруту, -1 якщо на кінці, 0 якщо всередині.
    """
    if routes[route_ind][0] == v:
        return 1
    if routes[route_ind][-1] == v:
        return -1
    return 0


def get_route_weight(route: list[int], weights: list[int]) -> int:
    """
    Загальна вага групи замовлень.
    """
    group_weight = 0
    for v in route:
        group_weight += weights[v]
    return group_weight


def get_new_weights(
    route_i, route_j, routes: list[list[int]], weights: list[int]
) -> tuple[int, list[int]]:
    """
    Ваги груп після злиття route_i і route_j.
    Повертає (merged_weight, other_weights): вага склеєної групи та ваги всіх інших груп.
    """
    merged_weight = 0
    for v in routes[route_i] + routes[route_j]:
        merged_weight += weights[v]

    other_weights = []
    for k, one_route in enumerate(routes):
        if k not in (route_i, route_j):
            other_weights.append(get_route_weight(one_route, weights))
    return merged_weight, other_weights


def assign_clark_wright(
    dist: Dist,
    warehouse: str,
    all_orders: list[Order],
    orders_ind: list[int],
    truck_capacities: list[int],
) -> tuple[list[list[int]], list[int]]:
    """
    Розподіл замовлень з економіями Кларка-Райта. Покращений жадібний алгоритм.
    """
    dist_matrix, weights = build_indexed_data(dist, warehouse, all_orders, orders_ind)
    savings = calc_savings(dist_matrix)
    routes = [[v] for v in range(1, len(weights))]

    for _, i, j in savings:
        route_i = find_route(i, routes)
        route_j = find_route(j, routes)
        if route_i == route_j:
            continue
        # can be equal if previously merged

        end_i = check_is_end_point(i, route_i, routes)
        end_j = check_is_end_point(j, route_j, routes)

        if end_i * end_j == 0:
            continue  # someone is in the midle of the route

        # consider merging i and j into one path
        merged_weight, other_weights = get_new_weights(
            route_i, route_j, routes, weights
        )
        if not can_fit_trucks(other_weights + [merged_weight], truck_capacities):
            continue

        if end_i == 1:
            routes[route_i].reverse()
        if end_j == -1:
            routes[route_j].reverse()
        merged_route = routes[route_i] + routes[route_j]

        # get new routes when 2 of them are merged
        new_routes = []
        for k, one_route in enumerate(routes):
            if k not in (route_i, route_j):
                new_routes.append(one_route)
        new_routes.append(merged_route)
        routes = new_routes

    # assigning groups in trucks
    group_weights = [get_route_weight(one_route, weights) for one_route in routes]

    groups_per_truck, _ = assign_groups_greedy(group_weights, truck_capacities)

    orders_per_truck = [[] for _ in truck_capacities]
    for ind_truck, group_inds in enumerate(groups_per_truck):
        for ind_of_group in group_inds:
            for v in routes[ind_of_group]:
                orders_per_truck[ind_truck].append(
                    orders_ind[v - 1]
                )  # cuz warehouse was 0th ind
    placed_orders = []
    for one_order_lst in orders_per_truck:
        one_order_lst.sort()
        placed_orders.extend(one_order_lst)

    # failed loads are unassigned as in greedy version
    # for quicker check I need placed_orders (which are in orders per truck)

    failed_loads = []
    for ind in orders_ind:
        if ind not in placed_orders:
            failed_loads.append(ind)

    return (orders_per_truck, failed_loads)


def get_destinations_one_truck(
    all_orders: list[Order], order_per_truck: list[int]
) -> list[str]:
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
    data: dict, dist: Dist, build_route: RouteBuilder, using_clark_wright: bool = True
) -> tuple[dict[int, list[int]], dict[int, list[str]], dict[int, int], list[int]]:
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

    okay_orders_ind, too_heavy_orders_ind = split_too_heavy(
        all_orders, truck_capacities
    )
    if using_clark_wright:
        orders_per_truck, failed_loads = assign_clark_wright(
            dist, warehouse, all_orders, okay_orders_ind, truck_capacities
        )
    else:
        orders_per_truck, failed_loads = assign_greedy(
            all_orders, okay_orders_ind, truck_capacities
        )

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
    unassigned_orders_id = [data["orders"][ind]["id"] for ind in failed_loads +too_heavy_orders_ind]
    return (truck_order_ids, truck_routes, truck_lengths, unassigned_orders_id)


if __name__ == "__main__":
    import doctest

    print(doctest.testmod())
