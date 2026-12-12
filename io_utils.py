"""Читання та проста перевірка вхідних даних."""

import json
import math


def is_positive_number(value):
    """Перевіряє, що значення є скінченним додатним числом (не bool)."""
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0
    )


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

    if not isinstance(data["warehouse"], str) or data["warehouse"] == "":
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
        if not isinstance(order["destination"], str) or order["destination"] == "":
            return "Пункт призначення має бути непорожнім рядком."
        if order["destination"] == data["warehouse"]:
            return "Пункт призначення замовлення не може збігатися зі складом."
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
        if not isinstance(road["from"], str) or not isinstance(road["to"], str):
            return "Назви пунктів на дорозі мають бути рядками."
        if road["from"] == "" or road["to"] == "":
            return "Назви пунктів на дорозі мають бути непорожніми рядками."
        if road["from"] == road["to"]:
            return "Дорога не може з'єднувати пункт із самим собою."
        if not is_positive_number(road["distance"]):
            return "Відстань дороги має бути додатним числом."

    return ""
