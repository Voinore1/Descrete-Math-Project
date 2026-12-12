"""Побудова графа та пошук найкоротших відстаней алгоритмом Дейкстри."""

import math


def build_graph(data):
    """Створює словник суміжності для неорієнтованого графа."""
    graph = {}

    def add_point(point):
        if point not in graph:
            graph[point] = {}

    add_point(data["warehouse"])

    for order in data["orders"]:
        add_point(order["destination"])

    for road in data["roads"]:
        start = road["from"]
        finish = road["to"]
        distance = road["distance"]

        add_point(start)
        add_point(finish)

        if finish not in graph[start] or distance < graph[start][finish]:
            graph[start][finish] = distance
            graph[finish][start] = distance

    return graph


def dijkstra(graph, start):
    """Повертає словник найкоротших відстаней від start до всіх вершин."""
    distances = {}
    unvisited = []

    for point in graph:
        distances[point] = math.inf
        unvisited.append(point)

    if start not in graph:
        return distances

    distances[start] = 0

    while len(unvisited) > 0:
        current = unvisited[0]

        for point in unvisited:
            if distances[point] < distances[current]:
                current = point

        if distances[current] == math.inf:
            break

        unvisited.remove(current)

        for neighbor in graph[current]:
            new_distance = distances[current] + graph[current][neighbor]

            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance

    return distances


def create_distance_matrix(graph):
    """Обчислює найкоротші відстані між усіма парами вершин."""
    matrix = {}

    for point in graph:
        matrix[point] = dijkstra(graph, point)

    return matrix
