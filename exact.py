# Максимальна кількість зупинок, з якою працює кожен алгоритм.
BRUTE_MAX = 8
HELD_KARP_MAX = 12


def route_length(dist, route):
    """Повертає довжину маршруту: суму відстаней між сусідніми вершинами."""
    total = 0
    for i in range(len(route) - 1):
        total = total + dist[route[i]][route[i + 1]]
    return total


def all_orders(items):
    """Повертає список усіх можливих порядків елементів списку items."""
    # Якщо елементів 0 або 1, порядок лише один.
    if len(items) <= 1:
        return [items]

    result = []
    for i in range(len(items)):
        first = items[i]                    # цей елемент ставимо першим
        rest = items[:i] + items[i + 1:]    # усі інші елементи
        for order in all_orders(rest):      # усі порядки для решти
            result.append([first] + order)  # first + порядок решти
    return result


def solve_route_brute(dist, depot, stops):
    """Перебирає всі порядки зупинок і повертає найкоротший маршрут
    (склад на початку й в кінці) та його довжину. Працює до 8 зупинок."""
    if len(stops) > BRUTE_MAX:
        raise ValueError("Перебір працює до " + str(BRUTE_MAX)
                         + " зупинок, а отримано " + str(len(stops)))

    best_route = None
    best_length = None

    for order in all_orders(stops):
        route = [depot] + order + [depot]
        length = route_length(dist, route)
        if best_length is None or length < best_length:
            best_route = route
            best_length = length

    return best_route, best_length


def best_path_from(dist, depot, current, remaining, memo):
    """Найкращий шлях із точки current через усі зупинки зі списку remaining
    і далі на склад. Повертає (порядок зупинок, довжина)."""
    # Нічого не лишилось відвідати: їдемо одразу на склад.
    if len(remaining) == 0:
        return [], dist[current][depot]

    # Якщо цей випадок уже рахували, беремо готову відповідь зі словника.
    key = (current, tuple(remaining))
    if key in memo:
        return memo[key]

    best_path = None
    best_length = None
    for i in range(len(remaining)):
        next_stop = remaining[i]                    # їдемо сюди наступною
        rest = remaining[:i] + remaining[i + 1:]    # решта зупинок
        rest_path, rest_length = best_path_from(
            dist, depot, next_stop, rest, memo)
        total = dist[current][next_stop] + rest_length
        if best_length is None or total < best_length:
            best_length = total
            best_path = [next_stop] + rest_path

    memo[key] = (best_path, best_length)    # запам'ятовуємо відповідь
    return best_path, best_length


def solve_route_heldkarp(dist, depot, stops):
    """Хелд-Карп: повертає найкоротший маршрут (склад на початку й в кінці)
    та його довжину. Працює до 12 зупинок."""
    if len(stops) > HELD_KARP_MAX:
        raise ValueError("Хелд-Карп працює до " + str(HELD_KARP_MAX)
                         + " зупинок, а отримано " + str(len(stops)))

    memo = {}
    path, length = best_path_from(dist, depot, depot, stops, memo)
    route = [depot] + path + [depot]
    return route, length


def solve_route_exact(dist, depot, stops):
    """Точний маршрут: до 8 зупинок використовує перебір, далі Хелд-Карп."""
    if len(stops) <= BRUTE_MAX:
        return solve_route_brute(dist, depot, stops)
    return solve_route_heldkarp(dist, depot, stops)


if __name__ == "__main__":
    dist = {
        "S": {"S": 0, "A": 3, "B": 2, "C": 8},
        "A": {"S": 3, "A": 0, "B": 1, "C": 5},
        "B": {"S": 2, "A": 1, "B": 0, "C": 6},
        "C": {"S": 8, "A": 5, "B": 6, "C": 0},
    }
    print(solve_route_brute(dist, "S", ["A", "B", "C"]))      # довжина 16
    print(solve_route_heldkarp(dist, "S", ["A", "B", "C"]))   # довжина 16
    print(solve_route_exact(dist, "S", ["A", "B", "C"]))      # довжина 16
    print(solve_route_exact(dist, "S", []))                   # (['S', 'S'], 0)
    print(solve_route_exact(dist, "S", ["C"]))                # (['S', 'C', 'S'], 16)
