"""Читання та проста перевірка вхідних даних."""

import json
import math

from distances import build_graph, dijkstra


def is_name(value):
    """Непорожній рядок без пробілів на початку та в кінці."""
    return isinstance(value, str) and value != "" and value == value.strip()


def is_positive_number(value):
    """Додатне скінченне число (не bool, не NaN, не Infinity)."""
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def read_input(file_path):
    """Зчитує JSON-файл і повертає (дані, повідомлення про помилку)."""
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)
    except FileNotFoundError:
        return None, "Файл не знайдено."
    except json.JSONDecodeError:
        return None, "Файл має неправильний формат JSON."

    error = validate_input(data)
    if error != "":
        return None, error

    return data, ""


def validate_input(data):
    """Перевіряє основні поля та значення вхідних даних."""
    if not isinstance(data, dict):
        return "У JSON має бути записаний словник (об'єкт)."

    required_fields = ["warehouse", "trucks", "orders", "roads"]
    for field in required_fields:
        if field not in data:
            return "У файлі немає обов'язкового поля: " + field

    if not is_name(data["warehouse"]):
        return "Назва складу має бути непорожнім рядком."

    if not isinstance(data["trucks"], list) or len(data["trucks"]) == 0:
        return "Поле trucks має містити список хоча б з однією вантажівкою."

    if not isinstance(data["orders"], list):
        return "Поле orders має бути списком."

    if not isinstance(data["roads"], list):
        return "Поле roads має бути списком."

    truck_ids = []
    for truck in data["trucks"]:
        if not isinstance(truck, dict):
            return "Кожна вантажівка має бути записана як об'єкт."
        if "id" not in truck or "capacity" not in truck:
            return "У кожної вантажівки мають бути id та capacity."
        if not is_positive_number(truck["capacity"]):
            return "Вантажопідйомність має бути додатним числом."
        if truck["id"] in truck_ids:
            return "Ідентифікатори вантажівок мають бути різними."
        truck_ids.append(truck["id"])

    order_ids = []
    for order in data["orders"]:
        if not isinstance(order, dict):
            return "Кожне замовлення має бути записане як об'єкт."
        if "id" not in order or "destination" not in order or "weight" not in order:
            return "У кожного замовлення мають бути id, destination та weight."
        if not is_name(order["destination"]):
            return "Пункт призначення має бути непорожнім рядком."
        if not is_positive_number(order["weight"]):
            return "Вага замовлення має бути додатним числом."
        if order["id"] in order_ids:
            return "Ідентифікатори замовлень мають бути різними."
        order_ids.append(order["id"])

    for road in data["roads"]:
        if not isinstance(road, dict):
            return "Кожна дорога має бути записана як об'єкт."
        if "from" not in road or "to" not in road or "distance" not in road:
            return "У кожної дороги мають бути from, to та distance."
        if not is_name(road["from"]) or not is_name(road["to"]):
            return "Назви пунктів мають бути непорожніми рядками без зайвих пробілів."
        if road["from"] == road["to"]:
            return "Дорога не може з'єднувати пункт із самим собою."
        if type(road["distance"]) is not int or road["distance"] <= 0:
            return "Відстань дороги має бути цілим додатним числом."

    graph = build_graph(data)
    reached = dijkstra(graph, data["warehouse"])
    for point in reached:
        if reached[point] == math.inf:
            return "Немає шляху від складу до пункту: " + point

    return ""
