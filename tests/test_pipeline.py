import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from distances import build_graph, create_distance_matrix
from io_utils import read_input, validate_input
from validator import validate_solution


def base_data():
    return {
        "warehouse": "S",
        "trucks": [{"id": 1, "capacity": 100}],
        "orders": [{"id": 1, "destination": "A", "weight": 20}],
        "roads": [{"from": "S", "to": "A", "distance": 5}],
    }


def test_io_utils_valid_missing_and_corrupted_json():
    """
    >>> test_io_utils_valid_missing_and_corrupted_json()
    True
    """
    data, error = read_input(str(ROOT / "tests" / "data" / "example.json"))
    if error != "" or data is None:
        return False

    missing_data, missing_err = read_input(str(ROOT / "tests" / "data" / "nonexistent_file_xyz.json"))
    if missing_data is not None or "не знайдено" not in missing_err.lower():
        return False

    with tempfile.TemporaryDirectory() as tmpdir:
        bad_json = Path(tmpdir) / "bad.json"
        bad_json.write_text("{not valid json", encoding="utf-8")
        parsed, parse_err = read_input(str(bad_json))
        if parsed is not None or "json" not in parse_err.lower():
            return False
    return True


def test_io_utils_rejects_invalid_values():
    """
    >>> test_io_utils_rejects_invalid_values()
    True
    """
    bad_bool_weight = base_data()
    bad_bool_weight["orders"][0]["weight"] = True
    if validate_input(bad_bool_weight) == "":
        return False

    bad_bool_dist = base_data()
    bad_bool_dist["roads"][0]["distance"] = True
    if validate_input(bad_bool_dist) == "":
        return False

    bad_empty_road = base_data()
    bad_empty_road["roads"][0]["to"] = ""
    if validate_input(bad_empty_road) == "":
        return False

    bad_warehouse_order = base_data()
    bad_warehouse_order["orders"][0]["destination"] = "S"
    if "складом" not in validate_input(bad_warehouse_order).lower():
        return False

    bad_zero_weight = base_data()
    bad_zero_weight["orders"][0]["weight"] = 0
    if validate_input(bad_zero_weight) == "":
        return False

    bad_neg_distance = base_data()
    bad_neg_distance["roads"][0]["distance"] = -3
    if validate_input(bad_neg_distance) == "":
        return False
    return True


def test_distances_indirect_duplicate_and_unreachable():
    """
    >>> test_distances_indirect_duplicate_and_unreachable()
    True
    """
    data = {
        "warehouse": "S",
        "trucks": [{"id": 1, "capacity": 50}],
        "orders": [
            {"id": 1, "destination": "A", "weight": 10},
            {"id": 2, "destination": "B", "weight": 10},
            {"id": 3, "destination": "ISLAND", "weight": 10},
        ],
        "roads": [
            {"from": "S", "to": "A", "distance": 10},
            {"from": "S", "to": "A", "distance": 4},  # коротше дублювання
            {"from": "S", "to": "B", "distance": 2},
            {"from": "B", "to": "A", "distance": 1},  # непрямий шлях S->B->A = 3
        ],
    }
    graph = build_graph(data)
    if graph["S"]["A"] != 4:
        return False
    dist = create_distance_matrix(graph)
    return dist["S"]["A"] == 3 and math.isinf(dist["S"]["ISLAND"])


def test_validator_catches_invalid_solutions():
    """
    >>> test_validator_catches_invalid_solutions()
    True
    """
    data = {
        "warehouse": "S",
        "trucks": [{"id": 1, "capacity": 10}, {"id": 2, "capacity": 10}],
        "orders": [
            {"id": 1, "destination": "A", "weight": 6},
            {"id": 2, "destination": "B", "weight": 6},
        ],
        "roads": [
            {"from": "S", "to": "A", "distance": 3},
            {"from": "S", "to": "B", "distance": 2},
        ],
    }
    dist = create_distance_matrix(build_graph(data))

    ok, _ = validate_solution(
        data,
        {1: [1], 2: [2]},
        {1: ["S", "A", "S"], 2: ["S", "B", "S"]},
        {1: 6, 2: 4},
        dist,
    )
    if not ok:
        return False

    # Перевантаження
    ok_over, _ = validate_solution(
        data,
        {1: [1, 2], 2: []},
        {1: ["S", "A", "B", "S"], 2: ["S", "S"]},
        {1: 10, 2: 0},
        dist,
    )
    if ok_over:
        return False

    # Пропущене замовлення
    ok_miss, _ = validate_solution(
        data,
        {1: [1], 2: []},
        {1: ["S", "A", "S"], 2: ["S", "S"]},
        {1: 6, 2: 0},
        dist,
    )
    if ok_miss:
        return False

    # Дубльоване замовлення
    ok_dup, _ = validate_solution(
        data,
        {1: [1, 2], 2: [2]},
        {1: ["S", "A", "B", "S"], 2: ["S", "B", "S"]},
        {1: 10, 2: 4},
        dist,
    )
    if ok_dup:
        return False

    # Маршрут не завершується на складі
    ok_open, _ = validate_solution(
        data,
        {1: [1], 2: [2]},
        {1: ["S", "A"], 2: ["S", "B", "S"]},
        {1: 3, 2: 4},
        dist,
    )
    if ok_open:
        return False

    # Неправильна довжина
    ok_len, _ = validate_solution(
        data,
        {1: [1], 2: [2]},
        {1: ["S", "A", "S"], 2: ["S", "B", "S"]},
        {1: 99, 2: 4},
        dist,
    )
    if ok_len:
        return False

    # Розірваний маршрут (inf)
    broken_dist = {
        "S": {"S": 0, "A": math.inf, "B": 2},
        "A": {"S": math.inf, "A": 0, "B": math.inf},
        "B": {"S": 2, "A": math.inf, "B": 0},
    }
    ok_inf, _ = validate_solution(
        data,
        {1: [1], 2: [2]},
        {1: ["S", "A", "S"], 2: ["S", "B", "S"]},
        {1: 6, 2: 4},
        broken_dist,
    )
    return not ok_inf


def test_main_cli_runs_on_example_and_lviv():
    """
    >>> test_main_cli_runs_on_example_and_lviv()
    True
    """
    for data_file in ("tests/data/example.json", "tests/data/lviv_novaposhta.json"):
        for algo in ("exact", "nn", "ant", "mst_approx"):
            proc = subprocess.run(
                [sys.executable, "main.py", data_file, "--algorithm", algo],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or "Валідатор: OK" not in proc.stdout:
                return False
    return True


def test_main_cli_compare_output_ant_params_and_strict():
    """
    >>> test_main_cli_compare_output_ant_params_and_strict()
    True
    """
    for data_file in ("tests/data/example.json", "tests/data/lviv_large.json"):
        proc = subprocess.run(
            [sys.executable, "main.py", data_file, "--compare"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return False
        for algo in ("exact", "nn", "ant", "mst_approx"):
            if algo not in proc.stdout:
                return False

    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = Path(tmpdir) / "result.json"
        proc_out = subprocess.run(
            [
                sys.executable,
                "main.py",
                "tests/data/lviv_large.json",
                "--algorithm",
                "ant",
                "--ants",
                "10",
                "--iterations",
                "20",
                "--alpha",
                "1.2",
                "--beta",
                "2.5",
                "--rho",
                "0.4",
                "--seed",
                "7",
                "-o",
                str(out_json),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc_out.returncode != 0 or "Валідатор: OK" not in proc_out.stdout:
            return False
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        for key in ("algorithm", "routes", "lengths", "valid"):
            if key not in payload:
                return False
        if payload["algorithm"] != "ant" or payload["valid"] is not True:
            return False

    proc_greedy = subprocess.run(
        [sys.executable, "main.py", "tests/data/lviv_novaposhta.json", "--algorithm", "exact", "--assign", "greedy"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_greedy.returncode != 0 or "Валідатор: OK" not in proc_greedy.stdout or "112.59" not in proc_greedy.stdout:
        return False

    proc_cw = subprocess.run(
        [sys.executable, "main.py", "tests/data/lviv_novaposhta.json", "--algorithm", "exact", "--assign", "clark_wright"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_cw.returncode != 0 or "Валідатор: OK" not in proc_cw.stdout or "88.69" not in proc_cw.stdout:
        return False

    proc_strict = subprocess.run(
        [sys.executable, "main.py", "tests/data/example.json", "--trucks", "50", "--strict"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc_strict.returncode == 1 and "не всі замовлення" in proc_strict.stdout.lower()


if __name__ == "__main__":
    import doctest

    result = doctest.testmod(verbose=True)
    if result.failed > 0:
        sys.exit(1)
