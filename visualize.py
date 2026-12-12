"""Проста візуалізація графа міста за допомогою matplotlib."""

import math
from pathlib import Path


def visualize_graph(graph, route=None, output_path=None):
    """
    Малює вершини та дороги.
    route може бути списком, наприклад ["A", "B", "C", "A"].
    Якщо вказано output_path, зберігає графік у файл замість показу вікна.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("Для візуалізації встановіть matplotlib: pip install matplotlib")
        return

    points = list(graph.keys())
    count = len(points)

    if count == 0:
        print("Немає вершин для відображення.")
        return

    positions = {}
    for index in range(count):
        angle = 2 * math.pi * index / count
        x = math.cos(angle)
        y = math.sin(angle)
        positions[points[index]] = (x, y)

    plt.figure(figsize=(8, 8))


    for start in graph:
        for finish in graph[start]:
            if points.index(start) < points.index(finish):
                x_values = [positions[start][0], positions[finish][0]]
                y_values = [positions[start][1], positions[finish][1]]

                road_is_in_route = False
                if route is not None:
                    for index in range(len(route) - 1):
                        if ((route[index] == start and route[index + 1] == finish)
                                or (route[index] == finish and route[index + 1] == start)):
                            road_is_in_route = True

                if road_is_in_route:
                    plt.plot(x_values, y_values, linewidth=3)
                else:
                    plt.plot(x_values, y_values, linewidth=1)

                middle_x = (x_values[0] + x_values[1]) / 2
                middle_y = (y_values[0] + y_values[1]) / 2
                plt.text(middle_x, middle_y, str(graph[start][finish]))


    for point in points:
        x = positions[point][0]
        y = positions[point][1]
        plt.scatter(x, y, s=500)
        plt.text(x, y, point, ha="center", va="center")

    plt.title("Граф міста")
    plt.axis("equal")
    plt.axis("off")
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
