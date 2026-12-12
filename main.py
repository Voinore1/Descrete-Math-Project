"""Головний CLI-модуль для запуску побудови, порівняння та перевірки маршрутів доставки."""

import argparse
import json
import math
import sys
import time
from pathlib import Path

from assign import plan_delivery
from distances import build_graph, create_distance_matrix
from exact import solve_route_brute, solve_route_exact, solve_route_heldkarp
from heuristics import ANT_PARAMS, solve_route_ant, solve_route_nn
from io_utils import read_input
from map_visualize import generate_map_image
from mst import lower_bound, one_tree_lower_bound, solve_route_mst_approx
from validator import validate_solution
from visualize import visualize_graph

ALGORITHM_ORDER = ["exact", "brute", "heldkarp", "mst_approx", "nn", "ant"]
ASSIGN_METHODS = ["clark_wright", "greedy"]


def make_solver(algorithm_name, ant_params=None):
    """Повертає функцію маршрутизації для вибраного алгоритму."""
    if algorithm_name == "ant":
        return lambda dist, depot, stops: solve_route_ant(
            dist, depot, stops, params=ant_params
        )
    solvers = {
        "exact": solve_route_exact,
        "brute": solve_route_brute,
        "heldkarp": solve_route_heldkarp,
        "mst_approx": solve_route_mst_approx,
        "nn": solve_route_nn,
    }
    return solvers[algorithm_name]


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
                text = f"{distance:.2f}" if isinstance(distance, float) else str(distance)
                print(f"{finish} = {text}", end="; ")
        print()


def print_unassigned(data, unassigned_ids):
    """Виводить попередження про нерозподілені замовлення з поясненням причини."""
    if not unassigned_ids:
        return

    order_by_id = {order["id"]: order for order in data["orders"]}
    max_capacity = max(truck["capacity"] for truck in data["trucks"])

    too_heavy = [
        oid for oid in unassigned_ids
        if oid in order_by_id and order_by_id[oid]["weight"] > max_capacity
    ]
    no_space = [oid for oid in unassigned_ids if oid not in too_heavy]

    print("\nПопередження: не всі замовлення вдалося розподілити!")
    if too_heavy:
        details = ", ".join(
            f"#{oid} ({order_by_id[oid]['weight']} > {max_capacity})" for oid in too_heavy
        )
        print(f"  Замовлення важчі за найбільшу вантажівку: {details}")
    if no_space:
        print(f"  Замовлення, для яких не вистачило місця: {no_space}")


def apply_cli_overrides(data, graph, args):
    """Застосовує --warehouse та --trucks до копії даних, перевіряючи коректність."""
    updated = dict(data)

    if args.warehouse is not None:
        if args.warehouse not in graph:
            return None, f"Склад '{args.warehouse}' відсутній серед вершин графа."
        for order in updated["orders"]:
            if order["destination"] == args.warehouse:
                return (
                    None,
                    f"Склад '{args.warehouse}' не може збігатися з пунктом призначення замовлення #{order['id']}.",
                )
        updated["warehouse"] = args.warehouse

    if args.trucks is not None:
        trucks = []
        for idx, cap in enumerate(args.trucks, start=1):
            if not math.isfinite(cap) or cap <= 0:
                return None, f"Вантажопідйомність вантажівки #{idx} має бути додатним скінченним числом."
            clean_cap = int(cap) if cap.is_integer() else cap
            trucks.append({"id": idx, "capacity": clean_cap})
        updated["trucks"] = trucks

    return updated, ""


def compute_bounds(data, matrix, truck_routes):
    """Обчислює MST та 1-дерево нижні межі для кожної вантажівки."""
    warehouse = data["warehouse"]
    mst_bounds = {}
    one_tree_bounds = {}
    for truck in data["trucks"]:
        tid = truck["id"]
        stops = truck_routes[tid][1:-1]
        mst_bounds[tid] = lower_bound(matrix, warehouse, stops)
        one_tree_bounds[tid] = one_tree_lower_bound(matrix, warehouse, stops)
    return mst_bounds, one_tree_bounds


def run_compare(data, matrix, ant_params, include_bounds=True, using_clark_wright=True):
    """Проганяє всі алгоритми маршрутизації та формує порівняльну таблицю."""
    rows = []
    for algo in ALGORITHM_ORDER:
        solver = make_solver(algo, ant_params=ant_params)
        start = time.perf_counter()
        try:
            truck_order_ids, truck_routes, truck_lengths, unassigned_ids = plan_delivery(
                data, matrix, solver, using_clark_wright=using_clark_wright
            )
        except ValueError as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            rows.append(
                {
                    "algorithm": algo,
                    "status": "limit",
                    "error": str(exc),
                    "elapsed_ms": elapsed_ms,
                }
            )
            continue

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        total_length = sum(truck_lengths.values())
        is_valid, messages = validate_solution(
            data, truck_order_ids, truck_routes, truck_lengths, matrix
        )

        entry = {
            "algorithm": algo,
            "status": "ok" if is_valid else "invalid",
            "total_length": total_length,
            "elapsed_ms": elapsed_ms,
            "unassigned": unassigned_ids,
            "valid": is_valid,
            "validator_messages": messages,
        }
        if include_bounds:
            mst_bounds, one_tree_bounds = compute_bounds(data, matrix, truck_routes)
            total_mst = sum(mst_bounds.values())
            total_ot = sum(one_tree_bounds.values())
            entry["total_mst_lb"] = total_mst
            entry["total_one_tree_lb"] = total_ot
            entry["ratio_to_mst"] = (total_length / total_mst) if total_mst > 0 else None
            entry["ratio_to_one_tree"] = (total_length / total_ot) if total_ot > 0 else None
        rows.append(entry)
    return rows


def print_compare_table(rows, include_bounds=True):
    """Друкує порівняльну таблицю алгоритмів у консоль."""
    print("\nПорівняння алгоритмів на поточних даних:")
    if include_bounds:
        header = (
            f"{'Алгоритм':<12} | {'Довжина':>10} | {'Час (мс)':>9} | "
            f"{'До MST':>7} | {'До 1-дер.':>9} | {'Валідатор'}"
        )
    else:
        header = f"{'Алгоритм':<12} | {'Довжина':>10} | {'Час (мс)':>9} | {'Валідатор'}"
    print(header)
    print("-" * len(header))

    for row in rows:
        if row["status"] == "limit":
            if include_bounds:
                print(
                    f"{row['algorithm']:<12} | {'—':>10} | {row['elapsed_ms']:>9.2f} | "
                    f"{'—':>7} | {'—':>9} | недоступно ({row['error']})"
                )
            else:
                print(
                    f"{row['algorithm']:<12} | {'—':>10} | {row['elapsed_ms']:>9.2f} | "
                    f"недоступно ({row['error']})"
                )
            continue

        valid_str = "OK" if row["valid"] else "ПОМИЛКА"
        if include_bounds:
            mst_str = f"{row['ratio_to_mst']:.2f}x" if row["ratio_to_mst"] is not None else "—"
            ot_str = f"{row['ratio_to_one_tree']:.2f}x" if row["ratio_to_one_tree"] is not None else "—"
            print(
                f"{row['algorithm']:<12} | {row['total_length']:>10.2f} | {row['elapsed_ms']:>9.2f} | "
                f"{mst_str:>7} | {ot_str:>9} | {valid_str}"
            )
        else:
            print(
                f"{row['algorithm']:<12} | {row['total_length']:>10.2f} | "
                f"{row['elapsed_ms']:>9.2f} | {valid_str}"
            )


def build_argument_parser():
    """Створює та налаштовує CLI-парсер argparse."""
    examples = (
        "Приклади використання:\n"
        "  python3 main.py tests/data/example.json --algorithm exact\n"
        "  python3 main.py tests/data/lviv_novaposhta.json --algorithm ant --map results/lviv_routes_map.png\n"
        "  python3 main.py tests/data/lviv_large.json --compare -o result.json\n"
        "  python3 main.py tests/data/lviv_novaposhta.json --algorithm exact --assign greedy\n"
        "  python3 main.py tests/data/lviv_novaposhta.json -a ant --ants 30 --iterations 150 --beta 3.5\n"
        "  python3 main.py tests/data/example.json --trucks 120 150 --warehouse A --strict"
    )
    parser = argparse.ArgumentParser(
        description="Оптимальна доставка замовлень: розподіл по вантажівках і побудова замкнутих маршрутів.",
        epilog=examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    core = parser.add_argument_group("Основні параметри")
    core.add_argument("file", help="Шлях до JSON-файлу з мапою, вантажівками та замовленнями.")
    core.add_argument(
        "-a",
        "--algorithm",
        choices=ALGORITHM_ORDER,
        default="nn",
        help="Алгоритм маршрутизації (типово: nn).",
    )
    core.add_argument(
        "--assign",
        choices=ASSIGN_METHODS,
        default="clark_wright",
        help="Метод розподілу замовлень по вантажівках (типово: clark_wright).",
    )
    core.add_argument(
        "--compare",
        action="store_true",
        help="Запустити та порівняти всі алгоритми на вхідному файлі.",
    )

    overrides = parser.add_argument_group("Перевизначення параметрів задачі")
    overrides.add_argument(
        "--warehouse",
        default=None,
        help="Перевизначити стартовий склад (назва вершини з графа).",
    )
    overrides.add_argument(
        "--trucks",
        type=float,
        nargs="+",
        default=None,
        metavar="CAP",
        help="Перевизначити вантажопідйомності вантажівок (наприклад: --trucks 450 400 350).",
    )

    ant_group = parser.add_argument_group("Параметри мурашиного алгоритму (--algorithm ant)")
    ant_group.add_argument(
        "--ants",
        type=int,
        default=ANT_PARAMS["n_ants"],
        help=f"Кількість мурах на ітерацію (типово: {ANT_PARAMS['n_ants']}).",
    )
    ant_group.add_argument(
        "--iterations",
        type=int,
        default=ANT_PARAMS["n_iterations"],
        help=f"Кількість ітерацій (типово: {ANT_PARAMS['n_iterations']}).",
    )
    ant_group.add_argument(
        "--alpha",
        type=float,
        default=ANT_PARAMS["alpha"],
        help=f"Вага феромону alpha (типово: {ANT_PARAMS['alpha']}).",
    )
    ant_group.add_argument(
        "--beta",
        type=float,
        default=ANT_PARAMS["beta"],
        help=f"Вага видимості beta (типово: {ANT_PARAMS['beta']}).",
    )
    ant_group.add_argument(
        "--rho",
        type=float,
        default=ANT_PARAMS["rho"],
        help=f"Коефіцієнт випаровування rho у [0, 1) (типово: {ANT_PARAMS['rho']}).",
    )
    ant_group.add_argument(
        "--seed",
        type=int,
        default=ANT_PARAMS["seed"],
        help=f"Seed генератора випадкових чисел (типово: {ANT_PARAMS['seed']}).",
    )

    output_group = parser.add_argument_group("Вивід, валідація та візуалізація")
    output_group.add_argument(
        "-o",
        "--output",
        default=None,
        help="Зберегти повний результат у JSON-файл.",
    )
    output_group.add_argument(
        "--matrix",
        action="store_true",
        help="Вивести повну матрицю найкоротших відстаней (Дейкстра).",
    )
    output_group.add_argument(
        "--no-bounds",
        action="store_true",
        help="Не обчислювати й не виводити нижні межі MST та 1-дерева.",
    )
    output_group.add_argument(
        "--strict",
        action="store_true",
        help="Завершити з кодом 1, якщо валідатор виявив помилки або є нерозподілені замовлення.",
    )
    output_group.add_argument(
        "-m",
        "--map",
        default=None,
        help="Зберегти карту маршрутів (PNG через matplotlib), якщо у JSON є coordinates.",
    )
    output_group.add_argument(
        "--draw",
        action="store_true",
        help="Показати базовий граф міста у вікні matplotlib.",
    )
    output_group.add_argument(
        "--save-graph",
        default=None,
        help="Зберегти базовий граф міста (matplotlib) у PNG-файл.",
    )
    output_group.add_argument(
        "--truck-id",
        type=int,
        default=None,
        help="ID вантажівки, маршрут якої підсвітити на базовому графі (--draw / --save-graph).",
    )

    return parser


def main():
    parser = build_argument_parser()
    args = parser.parse_args()

    data, error = read_input(args.file)
    if error != "":
        print("Помилка:", error)
        sys.exit(1)

    graph = build_graph(data)
    data, override_error = apply_cli_overrides(data, graph, args)
    if override_error != "":
        print("Помилка параметрів:", override_error)
        sys.exit(1)

    t_dijkstra_start = time.perf_counter()
    matrix = create_distance_matrix(graph)
    dijkstra_ms = (time.perf_counter() - t_dijkstra_start) * 1000.0

    ant_params = {
        "n_ants": args.ants,
        "n_iterations": args.iterations,
        "alpha": args.alpha,
        "beta": args.beta,
        "rho": args.rho,
        "seed": args.seed,
    }

    print("Файл успішно прочитано.")
    print(
        f"Склад: {data['warehouse']} | Вершин у графі: {len(graph)} | "
        f"Вантажівок: {len(data['trucks'])} | Замовлень: {len(data['orders'])}"
    )
    print(f"Матриця відстаней (Дейкстра): {dijkstra_ms:.2f} мс")
    print(f"Обраний алгоритм: {args.algorithm} | Розподіл: {args.assign}")

    if args.matrix:
        print_distance_matrix(matrix)

    use_cw = args.assign == "clark_wright"
    solver = make_solver(args.algorithm, ant_params=ant_params)
    start_time = time.perf_counter()
    try:
        truck_order_ids, truck_routes, truck_lengths, unassigned_ids = plan_delivery(
            data, matrix, solver, using_clark_wright=use_cw
        )
    except ValueError as exc:
        print(f"Помилка побудови маршруту: {exc}")
        print("Підказка: для великої кількості зупинок скористайтеся --algorithm nn, ant або mst_approx.")
        sys.exit(1)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    order_by_id = {order["id"]: order for order in data["orders"]}
    include_bounds = not args.no_bounds
    if include_bounds:
        mst_bounds, one_tree_bounds = compute_bounds(data, matrix, truck_routes)
    else:
        mst_bounds, one_tree_bounds = {}, {}

    print(f"\nРезультати маршрутизації (час: {elapsed_ms:.2f} мс):")
    total_length = 0.0
    total_mst = 0.0
    total_one_tree = 0.0
    first_nonempty_route = None

    for truck in data["trucks"]:
        tid = truck["id"]
        route = truck_routes[tid]
        length = truck_lengths[tid]
        order_ids = truck_order_ids[tid]
        stops = route[1:-1]
        load = sum(order_by_id[oid]["weight"] for oid in order_ids)

        total_length += length
        if first_nonempty_route is None and stops:
            first_nonempty_route = route

        print(f"\nВантажівка #{tid} (завантаження {load}/{truck['capacity']}, зупинок: {len(stops)}):")
        print(f"  Замовлення: {order_ids}")
        print(f"  Маршрут: {' -> '.join(route)}")
        if include_bounds:
            mst_lb = mst_bounds[tid]
            one_tree_lb = one_tree_bounds[tid]
            total_mst += mst_lb
            total_one_tree += one_tree_lb
            print(f"  Довжина: {length:.2f} | Нижня межа MST: {mst_lb:.2f} | 1-дерево: {one_tree_lb:.2f}")
        else:
            print(f"  Довжина: {length:.2f}")

    if include_bounds:
        print(
            f"\nРазом по автопарку: {total_length:.2f} "
            f"(сума MST: {total_mst:.2f}, сума 1-дерев: {total_one_tree:.2f})"
        )
    else:
        print(f"\nРазом по автопарку: {total_length:.2f}")

    print_unassigned(data, unassigned_ids)

    is_valid, messages = validate_solution(
        data, truck_order_ids, truck_routes, truck_lengths, matrix
    )
    status = "OK" if is_valid else "ПОМИЛКИ"
    print(f"\nВалідатор: {status} — {'; '.join(messages)}")

    compare_rows = None
    if args.compare:
        compare_rows = run_compare(
            data,
            matrix,
            ant_params=ant_params,
            include_bounds=include_bounds,
            using_clark_wright=use_cw,
        )
        print_compare_table(compare_rows, include_bounds=include_bounds)

    if args.output:
        result_payload = {
            "file": args.file,
            "warehouse": data["warehouse"],
            "algorithm": args.algorithm,
            "assign": args.assign,
            "dijkstra_ms": round(dijkstra_ms, 3),
            "elapsed_ms": round(elapsed_ms, 3),
            "total_length": round(total_length, 4),
            "assignments": {str(k): v for k, v in truck_order_ids.items()},
            "routes": {str(k): v for k, v in truck_routes.items()},
            "lengths": {str(k): round(float(v), 4) for k, v in truck_lengths.items()},
            "unassigned": unassigned_ids,
            "valid": is_valid,
            "validator_messages": messages,
        }
        if include_bounds:
            result_payload["mst_lower_bounds"] = {
                str(k): round(float(v), 4) for k, v in mst_bounds.items()
            }
            result_payload["one_tree_lower_bounds"] = {
                str(k): round(float(v), 4) for k, v in one_tree_bounds.items()
            }
        if compare_rows is not None:
            result_payload["comparison"] = compare_rows

        out_path = Path(args.output)
        out_path.write_text(
            json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"\nРезультат збережено у JSON: {out_path}")

    if args.map:
        if isinstance(data.get("coordinates"), dict) and data["coordinates"]:
            saved_path = generate_map_image(
                data=data,
                graph=graph,
                dist=matrix,
                truck_order_ids=truck_order_ids,
                truck_routes=truck_routes,
                truck_lengths=truck_lengths,
                algorithm_name=f"{args.algorithm} ({args.assign})",
                output_path=args.map,
            )
            print(f"Карту маршрутів збережено у: {saved_path}")
        else:
            print("Карту не створено: у вхідному JSON відсутнє поле 'coordinates'.")

    selected_route = first_nonempty_route
    if args.truck_id is not None:
        if args.truck_id not in truck_routes:
            print(f"Помилка: вантажівку #{args.truck_id} не знайдено.")
            sys.exit(1)
        selected_route = truck_routes[args.truck_id]

    if args.save_graph:
        visualize_graph(graph, route=selected_route, output_path=args.save_graph)
        print(f"Граф збережено у: {args.save_graph}")

    if args.draw:
        visualize_graph(graph, route=selected_route)

    if args.strict and (not is_valid or unassigned_ids):
        sys.exit(1)


if __name__ == "__main__":
    main()
