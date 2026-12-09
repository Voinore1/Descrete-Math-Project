"""Алгоритм Пріма (MST), нижні межі довжини маршруту та 2-наближення.

Модуль для командного проєкту «Оптимальна доставка замовлень».
Працює з повною таблицею найкоротших відстаней dist[u][v], яку готує Дейкстра.
"""

import math

from exact import route_length


def unique_vertices(vertices):
    """Повертає новий список унікальних вершин зі збереженням порядку."""
    seen = set()
    unique = []
    for vertex in vertices:
        if vertex not in seen:
            seen.add(vertex)
            unique.append(vertex)
    return unique


def validate_distance(dist, u, v):
    """Перевіряє коректність відстані dist[u][v] і повертає її значення."""
    if u not in dist:
        raise ValueError(f"Вершина '{u}' відсутня в таблиці відстаней dist")
    if v not in dist[u]:
        raise ValueError(
            f"Відстань від '{u}' до '{v}' відсутня в таблиці dist"
        )

    weight = dist[u][v]
    if weight is None or isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise ValueError(
            f"Некоректна відстань dist['{u}']['{v}']: {weight!r}"
        )
    if math.isnan(weight) or math.isinf(weight) or weight < 0:
        raise ValueError(
            f"Відстань dist['{u}']['{v}'] має бути невід'ємним скінченним числом, отримано {weight!r}"
        )
    return weight


def prim_mst(dist, vertices):
    """Будує мінімальне остовне дерево (MST) алгоритмом Пріма за O(V^2).

    Вхід:
        dist: повна таблиця відстаней виду dist[u][v].
        vertices: послідовність вершин, які треба з'єднати в дерево.

    Вихід:
        (edges, total_weight), де edges — список ребер (u, v, weight),
        а total_weight — сумарна вага мінімального остовного дерева.
    """
    nodes = unique_vertices(vertices)
    for node in nodes:
        if node not in dist:
            raise ValueError(f"Вершина '{node}' відсутня в таблиці відстаней dist")

    if len(nodes) <= 1:
        return [], 0

    start = nodes[0]
    visited = {start}
    min_dist = {}
    parent = {}

    for node in nodes[1:]:
        min_dist[node] = validate_distance(dist, start, node)
        parent[node] = start

    edges = []
    total_weight = 0

    while len(visited) < len(nodes):
        best_node = None
        best_weight = None
        for node in nodes:
            if node not in visited:
                weight = min_dist[node]
                if best_weight is None or weight < best_weight:
                    best_weight = weight
                    best_node = node

        visited.add(best_node)
        edges.append((parent[best_node], best_node, best_weight))
        total_weight += best_weight

        for node in nodes:
            if node not in visited:
                weight = validate_distance(dist, best_node, node)
                if weight < min_dist[node]:
                    min_dist[node] = weight
                    parent[node] = best_node

    return edges, total_weight


def lower_bound(dist, depot, stops=None):
    """Повертає MST-нижню межу довжини замкнутого маршруту (склад + зупинки).

    Підтримує два способи виклику:
        lower_bound(dist, depot, stops) — основний формат (як solve_route_exact).
        lower_bound(dist, vertices)     — сумісний формат, якщо передано один список вершин.
    """
    if stops is None:
        if isinstance(depot, str):
            raise ValueError("Передайте список зупинок stops або список усіх вершин")
        vertices = list(depot)
        _, total_weight = prim_mst(dist, vertices)
        return total_weight

    if depot not in dist:
        raise ValueError(f"Склад '{depot}' відсутній у таблиці відстаней dist")

    vertices = [depot] + [stop for stop in stops if stop != depot]
    _, total_weight = prim_mst(dist, vertices)
    return total_weight


def one_tree_lower_bound(dist, depot, stops):
    """Повертає підсилену нижню межу через 1-дерево з коренем у складі depot.

    Ідея: будь-який замкнутий маршрут через depot і всі stops складається з
    двох інцидентних складу ребер (сума яких >= суми двох найкоротших ребер із depot)
    та остовного шляху по зупинках stops (довжина якого >= MST(stops)).
    """
    if depot not in dist:
        raise ValueError(f"Склад '{depot}' відсутній у таблиці відстаней dist")

    unique_stops = [stop for stop in unique_vertices(stops) if stop != depot]
    if len(unique_stops) == 0:
        return 0
    if len(unique_stops) == 1:
        edge_weight = validate_distance(dist, depot, unique_stops[0])
        return 2 * edge_weight

    _, stops_mst_weight = prim_mst(dist, unique_stops)
    depot_edges = sorted(validate_distance(dist, depot, stop) for stop in unique_stops)
    return stops_mst_weight + depot_edges[0] + depot_edges[1]


def solve_route_mst_approx(dist, depot, stops):
    """Будує наближений маршрут обходом MST у глибину (гарантія <= 2 * OPT на метриці).

    Має той самий підпис (dist, depot, stops) -> (route, length), що й точні алгоритми.
    """
    if depot not in dist:
        raise ValueError(f"Склад '{depot}' відсутній у таблиці відстаней dist")

    unique_stops = [stop for stop in unique_vertices(stops) if stop != depot]
    if not unique_stops:
        return [depot, depot], 0

    nodes = [depot] + unique_stops
    edges, _ = prim_mst(dist, nodes)

    adjacency = {node: [] for node in nodes}
    for u, v, _ in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)

    order = []
    seen = set()

    def dfs(node):
        seen.add(node)
        order.append(node)
        for neighbor in adjacency[node]:
            if neighbor not in seen:
                dfs(neighbor)

    dfs(depot)
    route = order + [depot]
    length = route_length(dist, route)
    return route, length


if __name__ == "__main__":
    example_dist = {
        "S": {"S": 0, "A": 3, "B": 2, "C": 8},
        "A": {"S": 3, "A": 0, "B": 1, "C": 5},
        "B": {"S": 2, "A": 1, "B": 0, "C": 6},
        "C": {"S": 8, "A": 5, "B": 6, "C": 0},
    }
    edges, mst_weight = prim_mst(example_dist, ["S", "A", "B", "C"])
    print("MST ребра:", edges)
    print("Нижня межа (MST):", lower_bound(example_dist, "S", ["A", "B", "C"]))
    print("Нижня межа (1-дерево):", one_tree_lower_bound(example_dist, "S", ["A", "B", "C"]))
    print("Маршрут MST x2:", solve_route_mst_approx(example_dist, "S", ["A", "B", "C"]))
