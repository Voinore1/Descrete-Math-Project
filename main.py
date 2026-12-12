"""Головний файл для запуску підготовки даних про доставку."""

import argparse

from io_utils import read_input
from distances import build_graph, create_distance_matrix
from map_visualize import run_and_visualize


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
        choices=["exact", "brute", "heldkarp", "mst_approx", "nn", "ant"],
        default="exact",
        help="Алгоритм маршруту (буде підключений після реалізації частин команди)."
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

    if args.draw:
        run_and_visualize(args.file, algorithm=args.algorithm)

    print("\nПідготовка даних завершена.")
    print("Побудову маршрутів буде підключено після об'єднання модулів команди.")


if __name__ == "__main__":
    main()
