"""Головний файл для запуску підготовки даних про доставку."""

import argparse

from io_utils import read_input
from distances import build_graph, create_distance_matrix
from visualise import visualize_graph
from exact import solve_route_exact, solve_route_brute, solve_route_heldkarp
from mst import solve_route_mst_approx
from assign import plan_delivery
from validator import validate_solution

ALGORITHMS = {
    "exact": solve_route_exact,
    "brute": solve_route_brute,
    "heldkarp": solve_route_heldkarp,
    "mst": solve_route_mst_approx,
}


def print_distance_matrix(matrix):
    """Виводить матрицю найкоротших відстаней."""
    print("\nМатриця найкоротших відстаней:")
    for start in matrix:
        print(start, end=": ")
        for finish in matrix[start]:
            distance = matrix[start][finish]
            if distance == float("inf"):
                print(finish + " = немає шляху", end="; ")
            else:
                print(finish + " = " + str(distance), end="; ")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Підготовка даних для програми доставки замовлень."
    )
    parser.add_argument("file", help="Шлях до JSON-файлу з даними.")
    parser.add_argument(
        "--algorithm",
        choices=list(ALGORITHMS),
        default="exact",
        help="Алгоритм маршруту."
    )
    parser.add_argument(
        "--draw",
        action="store_true",
        help="Показати граф міста."
    )

    args = parser.parse_args()

    data, error = read_input(args.file)

    if error != "":
        print("Помилка:", error)
        return

    print("Файл успішно прочитано.")
    print("Обраний алгоритм:", args.algorithm)

    graph = build_graph(data)
    matrix = create_distance_matrix(graph)

    print("\nКількість вершин:", len(graph))
    print("Кількість вантажівок:", len(data["trucks"]))
    print("Кількість замовлень:", len(data["orders"]))

    print_distance_matrix(matrix)

    try:
        assignments, routes, lengths, unassigned = plan_delivery(
            data, matrix, ALGORITHMS[args.algorithm])
    except ValueError as error:
        print("Помилка:", error)
        return

    print("\nМаршрути:")
    for truck_id in routes:
        print(truck_id, ":", " -> ".join(routes[truck_id]),
              "| довжина", lengths[truck_id])
    print("Загальна довжина:", sum(lengths.values()))
    if unassigned:
        print("Не розподілено замовлення:", unassigned)

    ok, messages = validate_solution(data, assignments, routes,
                                     lengths, matrix)
    print("\n".join(messages))

    if args.draw:
        visualize_graph(graph)


if __name__ == "__main__":
    main()
