"""Евристики: найближчий сусід і мурашиний алгоритм."""
import random

ANT_PARAMS = {
    "n_ants": 20,
    "n_iterations": 100,
    "alpha": 1.0,   # вплив феромону
    "beta": 3.0,    # вплив видимості (1 / відстань)
    "rho": 0.5,     # коефіцієнт випаровування
    "q": 1.0,       # кількість феромону, який відкладає мураха
    "seed": 42,     # для відтворюваності
}


def _route_length(dist, route):
    """Сума довжин ребер маршруту за матрицею dist (int або float)."""
    return sum(dist[a][b] for a, b in zip(route, route[1:]))


def solve_route_nn(dist, depot, stops):
    """Найближчий сусід. Повертає (route, length).

    При однакових відстанях обирається зупинка, що раніше стоїть у stops.
    """
    if not stops:
        return [depot, depot], 0

    remaining = list(stops)          # копія
    route = [depot]
    current = depot
    while remaining:
        nxt = min(remaining, key=lambda s: dist[current][s])
        remaining.remove(nxt)
        route.append(nxt)
        current = nxt
    route.append(depot)
    return route, _route_length(dist, route)


def solve_route_ant(dist, depot, stops, params=None):
    """Мурашиний алгоритм (Ant System). Повертає (route, length)."""
    p = {**ANT_PARAMS, **(params or {})}
    if p["n_ants"] < 1:
        raise ValueError("Кількість мурах (n_ants) має бути >= 1.")
    if p["n_iterations"] < 1:
        raise ValueError("Кількість ітерацій (n_iterations) має бути >= 1.")
    if not (0 <= p["rho"] < 1):
        raise ValueError("Коефіцієнт випаровування (rho) має бути в діапазоні [0, 1).")

    if not stops:
        return [depot, depot], 0

    # Початкове рішення від найближчого сусіда: результат не гірший за nn.
    best_route, best_len = solve_route_nn(dist, depot, stops)
    if len(stops) == 1 or best_len == 0:
        return best_route, best_len

    rng = random.Random(p["seed"])

    nodes = [depot] + list(stops)    # індекс 0 = склад
    n = len(nodes)
    d = [[dist[a][b] for b in nodes] for a in nodes]
    eta = [[0.0 if i == j else 1.0 / max(d[i][j], 1e-9) for j in range(n)]
           for i in range(n)]
    tau = [[1.0 / best_len] * n for _ in range(n)]
    best_idx = [nodes.index(v) for v in best_route]

    def tour_len(path):
        return sum(d[a][b] for a, b in zip(path, path[1:]))

    for _ in range(p["n_iterations"]):
        tours = []
        for _ in range(p["n_ants"]):
            cur, path, unvisited = 0, [0], list(range(1, n))
            while unvisited:
                weights = [(tau[cur][j] ** p["alpha"]) * (eta[cur][j] ** p["beta"])
                           for j in unvisited]
                nxt = rng.choices(unvisited, weights=weights)[0]
                unvisited.remove(nxt)
                path.append(nxt)
                cur = nxt
            path.append(0)
            length = tour_len(path)
            tours.append((path, length))
            if length < best_len:
                best_len, best_idx = length, path

        # випаровування
        for i in range(n):
            for j in range(n):
                tau[i][j] *= (1.0 - p["rho"])
        # відкладання феромону (симетрично)
        for path, length in tours:
            add = p["q"] / length
            for a, b in zip(path, path[1:]):
                tau[a][b] += add
                tau[b][a] += add

    route = [nodes[i] for i in best_idx]
    return route, best_len


if __name__ == '__main__':
    dista = {
        "S": {"S": 0, "A": 3, "B": 2, "C": 8},
        "A": {"S": 3, "A": 0, "B": 1, "C": 5},
        "B": {"S": 2, "A": 1, "B": 0, "C": 6},
        "C": {"S": 8, "A": 5, "B": 6, "C": 0},
    }
    print(solve_route_ant(dista, "S", ["A", "B", "C"]))   # довжина 16
    print(solve_route_nn(dista, "S", ["A", "B", "C"]))      # довжина 16
    print(solve_route_nn(dista, "S", []))                   # (['S', 'S'], 0)
    print(solve_route_nn(dista, "S", ["C"]))                # (['S', 'C', 'S'], 16)
