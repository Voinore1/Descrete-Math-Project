"""Перевірка розподілу замовлень і маршрутів вантажівок."""


def validate_solution(data, assignments, routes, route_lengths, distance_matrix):
    """
    Перевіряє результат.

    assignments: {truck_id: [order_id, ...]}
    routes: {truck_id: [склад, пункт, ..., склад]}
    route_lengths: {truck_id: довжина маршруту}
    distance_matrix: матриця з create_distance_matrix()
    """
    errors = []
    warehouse = data["warehouse"]

    order_by_id = {}
    for order in data["orders"]:
        order_by_id[order["id"]] = order

    truck_by_id = {}
    for truck in data["trucks"]:
        truck_by_id[truck["id"]] = truck

    assigned_order_ids = []
    for truck_id in assignments:
        if truck_id not in truck_by_id:
            errors.append("У розподілі є невідома вантажівка: " + str(truck_id))
            continue

        for order_id in assignments[truck_id]:
            if order_id not in order_by_id:
                errors.append("Знайдено невідоме замовлення: " + str(order_id))
            else:
                assigned_order_ids.append(order_id)

    for order_id in order_by_id:
        count = assigned_order_ids.count(order_id)
        if count == 0:
            errors.append("Замовлення не розподілено: " + str(order_id))
        elif count > 1:
            errors.append("Замовлення розподілено більше одного разу: " + str(order_id))

    for truck_id, truck in truck_by_id.items():
        total_weight = 0

        if truck_id in assignments:
            for order_id in assignments[truck_id]:
                if order_id in order_by_id:
                    total_weight += order_by_id[order_id]["weight"]

        if total_weight > truck["capacity"]:
            errors.append("Вантажівка " + str(truck_id) + " перевантажена.")

    for truck_id in truck_by_id:
        if truck_id not in routes:
            errors.append("Для вантажівки " + str(truck_id) + " немає маршруту.")
            continue

        route = routes[truck_id]

        if len(route) < 2:
            errors.append("Маршрут має містити склад на початку і в кінці.")
            continue

        if route[0] != warehouse or route[-1] != warehouse:
            errors.append("Маршрут вантажівки " + str(truck_id) +
                          " має починатися і закінчуватися на складі.")

        stops = route[1:-1]
        if len(stops) != len(set(stops)):
            errors.append("У маршруті вантажівки " + str(truck_id) +
                          " пункт призначення повторюється.")

        expected_stops = []
        if truck_id in assignments:
            for order_id in assignments[truck_id]:
                if order_id in order_by_id:
                    destination = order_by_id[order_id]["destination"]
                    if destination not in expected_stops:
                        expected_stops.append(destination)

        if set(stops) != set(expected_stops):
            errors.append("Зупинки маршруту вантажівки " + str(truck_id) +
                          " не відповідають її замовленням.")

        calculated_length = 0
        route_can_be_calculated = True

        for index in range(len(route) - 1):
            start = route[index]
            finish = route[index + 1]

            if start not in distance_matrix or finish not in distance_matrix[start]:
                route_can_be_calculated = False
                break

            distance = distance_matrix[start][finish]
            if distance == float("inf"):
                route_can_be_calculated = False
                break

            calculated_length += distance

        if not route_can_be_calculated:
            errors.append("Неможливо обчислити довжину маршруту вантажівки " +
                          str(truck_id) + ".")
        elif truck_id not in route_lengths:
            errors.append("Не вказано довжину маршруту вантажівки " + str(truck_id) + ".")
        elif abs(calculated_length - route_lengths[truck_id]) > 0.000001:
            errors.append("Неправильно вказана довжина маршруту вантажівки " +
                          str(truck_id) + ".")

    if len(errors) == 0:
        return True, ["Усі перевірки пройдено."]

    return False, errors
