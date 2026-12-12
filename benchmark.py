"""Бенчмарк точності й часу роботи алгоритмів маршрутизації та побудова графіків.

Модуль порівнює повний перебір, метод Хелда–Карпа, нижні межі Пріма (MST та 1-дерево),
наближення MST x2.
"""

import argparse
import random
import time
from pathlib import Path

from exact import BRUTE_MAX, HELD_KARP_MAX, solve_route_brute, solve_route_heldkarp
from mst import lower_bound, one_tree_lower_bound, solve_route_mst_approx
from heuristics import solve_route_ant, solve_route_nn



def generate_metric_dist(n_stops, seed=0):
    """Генерує зв'язний граф доріг і будує повну метричну таблицю відстаней.

    Спочатку будується випадкове остовне дерево (для гарантованої зв'язності),
    далі додаються додаткові дороги (~38% можливих пар) і запускається алгоритм
    Флойда–Воршелла — так само, як Дейкстра дає найкоротші шляхи між усіма парами.
    """
    rng = random.Random(seed)
    names = ["S"] + [f"P{i}" for i in range(n_stops)]
    total = len(names)
    inf = 10 ** 9

    matrix = [[0 if i == j else inf for j in range(total)] for i in range(total)]

    for i in range(1, total):
        parent = rng.randrange(0, i)
        weight = rng.randint(2, 15)
        matrix[i][parent] = weight
        matrix[parent][i] = weight

    for i in range(total):
        for j in range(i + 1, total):
            if matrix[i][j] == inf and rng.random() < 0.38:
                weight = rng.randint(2, 20)
                matrix[i][j] = weight
                matrix[j][i] = weight

    for k in range(total):
        for i in range(total):
            for j in range(total):
                cand = matrix[i][k] + matrix[k][j]
                if cand < matrix[i][j]:
                    matrix[i][j] = cand

    dist = {}
    for i, u in enumerate(names):
        dist[u] = {v: matrix[i][j] for j, v in enumerate(names)}
    return dist, "S", names[1:]


def measure_algorithm(func, dist, depot, stops):
    """Вимірює час виконання алгоритму func у секундах і повертає (результат, час)."""
    start = time.perf_counter()
    result = func(dist, depot, stops)
    elapsed = time.perf_counter() - start
    return result, elapsed


def _mean(values):
    """Повертає середнє значення непорожнього списку або None."""
    if not values:
        return None
    return sum(values) / len(values)


def run_benchmark(sizes=None, trials=3, seed=42):
    """Запускає серію експериментів для заданих кількостей зупинок.

    Повертає список словників зі середніми часами (мс), довжинами маршрутів
    і відносними показниками якості.
    """
    if sizes is None:
        sizes = list(range(4, 13))

    results = []
    for n in sizes:
        brute_times = []
        heldkarp_times = []
        mst_lb_times = []
        mst_approx_times = []
        nn_times = []
        ant_times = []

        exact_lens = []
        mst_lb_lens = []
        one_tree_lb_lens = []
        mst_approx_lens = []
        nn_lens = []
        ant_lens = []

        for trial in range(trials):
            trial_seed = seed + n * 100 + trial
            dist, depot, stops = generate_metric_dist(n, seed=trial_seed)

            if n <= BRUTE_MAX:
                (_, _), elapsed = measure_algorithm(solve_route_brute, dist, depot, stops)
                brute_times.append(elapsed * 1000.0)

            if n <= HELD_KARP_MAX:
                (_, exact_len), elapsed = measure_algorithm(
                    solve_route_heldkarp, dist, depot, stops
                )
                heldkarp_times.append(elapsed * 1000.0)
                exact_lens.append(exact_len)

            mst_len, elapsed = measure_algorithm(lower_bound, dist, depot, stops)
            mst_lb_times.append(elapsed * 1000.0)
            mst_lb_lens.append(mst_len)

            one_tree_len = one_tree_lower_bound(dist, depot, stops)
            one_tree_lb_lens.append(one_tree_len)

            (_, approx_len), elapsed = measure_algorithm(
                solve_route_mst_approx, dist, depot, stops
            )
            mst_approx_times.append(elapsed * 1000.0)
            mst_approx_lens.append(approx_len)

            if solve_route_nn is not None:
                (_, nn_len), elapsed = measure_algorithm(solve_route_nn, dist, depot, stops)
                nn_times.append(elapsed * 1000.0)
                nn_lens.append(nn_len)

            if solve_route_ant is not None:
                (_, ant_len), elapsed = measure_algorithm(solve_route_ant, dist, depot, stops)
                ant_times.append(elapsed * 1000.0)
                ant_lens.append(ant_len)

        exact_avg = _mean(exact_lens)
        mst_avg = _mean(mst_lb_lens)
        one_tree_avg = _mean(one_tree_lb_lens)
        approx_avg = _mean(mst_approx_lens)

        row = {
            "n": n,
            "brute_ms": _mean(brute_times),
            "heldkarp_ms": _mean(heldkarp_times),
            "mst_lb_ms": _mean(mst_lb_times),
            "mst_approx_ms": _mean(mst_approx_times),
            "nn_ms": _mean(nn_times),
            "ant_ms": _mean(ant_times),
            "exact_len": exact_avg,
            "mst_lb_len": mst_avg,
            "one_tree_lb_len": one_tree_avg,
            "mst_approx_len": approx_avg,
            "nn_len": _mean(nn_lens),
            "ant_len": _mean(ant_lens),
            "lb_pct_of_exact": (mst_avg / exact_avg * 100.0) if exact_avg else None,
            "one_tree_pct_of_exact": (
                (one_tree_avg / exact_avg * 100.0) if exact_avg else None
            ),
            "approx_gap_pct": (
                ((approx_avg - exact_avg) / exact_avg * 100.0) if exact_avg else None
            ),
            "approx_to_lb_ratio": (approx_avg / mst_avg) if mst_avg else None,
        }
        results.append(row)

    return results


def format_ms(val):
    if val is None:
        return "—"
    if val < 0.01:
        return f"{val:.4f}"
    if val < 10:
        return f"{val:.2f}"
    return f"{val:.1f}"


def format_num(val):
    if val is None:
        return "—"
    return f"{val:.1f}"


def format_pct(val):
    if val is None:
        return "—"
    return f"{val:.1f}%"


def format_table(results):
    """Форматує зведену таблицю результатів бенчмарку у вигляді Markdown-таблиці."""
    if not results:
        return "Немає даних для відображення."

    has_nn = any(r.get("nn_ms") is not None for r in results)
    has_ant = any(r.get("ant_ms") is not None for r in results)

    headers = [
        "n",
        "Перебір (мс)",
        "Хелд-Карп (мс)",
        "Прім MST (мс)",
        "MST ×2 (мс)",
    ]
    if has_nn:
        headers.append("NN (мс)")
    if has_ant:
        headers.append("Ant (мс)")

    headers.extend([
        "MST",
        "1-дерево",
        "Точний",
        "MST ×2",
    ])
    if has_nn:
        headers.append("NN")
    if has_ant:
        headers.append("Ant")

    headers.extend([
        "MST/Точн.",
        "1-дер./Точн.",
        "Розрив ×2",
    ])

    rows = []
    for r in results:
        line = [
            str(r["n"]),
            format_ms(r["brute_ms"]),
            format_ms(r["heldkarp_ms"]),
            format_ms(r["mst_lb_ms"]),
            format_ms(r["mst_approx_ms"]),
        ]
        if has_nn:
            line.append(format_ms(r.get("nn_ms")))
        if has_ant:
            line.append(format_ms(r.get("ant_ms")))

        line.extend([
            format_num(r["mst_lb_len"]),
            format_num(r["one_tree_lb_len"]),
            format_num(r["exact_len"]),
            format_num(r["mst_approx_len"]),
        ])
        if has_nn:
            line.append(format_num(r.get("nn_len")))
        if has_ant:
            line.append(format_num(r.get("ant_len")))

        line.extend([
            format_pct(r["lb_pct_of_exact"]),
            format_pct(r["one_tree_pct_of_exact"]),
            format_pct(r["approx_gap_pct"]),
        ])
        rows.append(line)

    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]

    def format_line(cells):
        return "| " + " | ".join(cell.rjust(widths[i]) if i > 0 else cell.ljust(widths[i]) for i, cell in enumerate(cells)) + " |"

    separator = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    lines = [format_line(headers), separator]
    for row in rows:
        lines.append(format_line(row))
    return "\n".join(lines)


def plot_benchmark(results, output_path="results/benchmark_results.png", trials=None):
    """Будує два графіки (час роботи та довжина/межі) і зберігає їх у файл."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False

    ns = [r["n"] for r in results]
    fig, (ax_time, ax_len) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)

    # Лівий графік: час виконання (логарифмічна шкала)
    brute_pts = [(r["n"], r["brute_ms"]) for r in results if r["brute_ms"] is not None]
    hk_pts = [(r["n"], r["heldkarp_ms"]) for r in results if r["heldkarp_ms"] is not None]
    mst_times = [max(r["mst_lb_ms"], 1e-4) for r in results]
    approx_times = [max(r["mst_approx_ms"], 1e-4) for r in results]

    if brute_pts:
        ax_time.plot(
            [p[0] for p in brute_pts],
            [max(p[1], 1e-4) for p in brute_pts],
            marker="o",
            linewidth=2.0,
            color="#d9534f",
            label="Повний перебір (n ≤ 8)",
        )
    if hk_pts:
        ax_time.plot(
            [p[0] for p in hk_pts],
            [max(p[1], 1e-4) for p in hk_pts],
            marker="s",
            linewidth=2.2,
            color="#0275d8",
            label="Хелд–Карп (n ≤ 12)",
        )
    ax_time.plot(
        ns,
        mst_times,
        marker="^",
        linewidth=2.0,
        color="#2e7d32",
        label="Прім MST (нижня межа)",
    )
    ax_time.plot(
        ns,
        approx_times,
        marker="D",
        linewidth=1.8,
        linestyle="--",
        color="#6f42c1",
        label="MST ×2 наближення",
    )

    nn_pts = [(r["n"], r["nn_ms"]) for r in results if r.get("nn_ms") is not None]
    if nn_pts:
        ax_time.plot(
            [p[0] for p in nn_pts],
            [max(p[1], 1e-4) for p in nn_pts],
            marker="v",
            linewidth=1.6,
            color="#f0ad4e",
            label="Найближчий сусід (NN)",
        )
    ant_pts = [(r["n"], r["ant_ms"]) for r in results if r.get("ant_ms") is not None]
    if ant_pts:
        ax_time.plot(
            [p[0] for p in ant_pts],
            [max(p[1], 1e-4) for p in ant_pts],
            marker="P",
            linewidth=1.6,
            color="#17a2b8",
            label="Мурашиний (Ant)",
        )

    ax_time.axhline(
        3000.0,
        color="#b91c1c",
        linestyle=":",
        linewidth=1.6,
        label="Обмеження часу виконання (3 с)",
    )
    ax_time.set_yscale("log")
    ax_time.set_title("Час роботи алгоритмів (лог-шкала)", fontsize=11.5, fontweight="bold")
    ax_time.set_xlabel("Кількість зупинок вантажівки (n)", fontsize=10)
    ax_time.set_ylabel("Середній час виконання (мс)", fontsize=10)
    ax_time.set_xticks(ns)
    ax_time.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_time.legend(fontsize=8.2, loc="upper left")

    # Правий графік: довжина маршрутів та нижні межі
    mst_lens = [r["mst_lb_len"] for r in results]
    one_tree_lens = [r["one_tree_lb_len"] for r in results]
    approx_lens = [r["mst_approx_len"] for r in results]
    exact_pts = [(r["n"], r["exact_len"]) for r in results if r["exact_len"] is not None]

    ax_len.plot(
        ns,
        mst_lens,
        marker="^",
        linewidth=2.0,
        color="#2e7d32",
        label="Нижня межа (MST Пріма)",
    )
    ax_len.plot(
        ns,
        one_tree_lens,
        marker="o",
        linewidth=2.0,
        color="#0d9488",
        label="1-дерево (підсилена межа)",
    )
    if exact_pts:
        ex_ns = [p[0] for p in exact_pts]
        ex_vals = [p[1] for p in exact_pts]
        ax_len.plot(
            ex_ns,
            ex_vals,
            marker="s",
            linewidth=2.2,
            color="#0275d8",
            label="Точний маршрут (Хелд–Карп)",
        )
        mst_for_fill = [r["mst_lb_len"] for r in results if r["exact_len"] is not None]
        ax_len.fill_between(
            ex_ns,
            mst_for_fill,
            ex_vals,
            color="#2e7d32",
            alpha=0.10,
            label="Зазор між MST і точним",
        )

    ax_len.plot(
        ns,
        approx_lens,
        marker="D",
        linewidth=1.9,
        linestyle="--",
        color="#6f42c1",
        label="MST ×2 наближення",
    )

    nn_len_pts = [(r["n"], r["nn_len"]) for r in results if r.get("nn_len") is not None]
    if nn_len_pts:
        ax_len.plot(
            [p[0] for p in nn_len_pts],
            [p[1] for p in nn_len_pts],
            marker="v",
            linewidth=1.6,
            color="#f0ad4e",
            label="Найближчий сусід (NN)",
        )
    ant_len_pts = [(r["n"], r["ant_len"]) for r in results if r.get("ant_len") is not None]
    if ant_len_pts:
        ax_len.plot(
            [p[0] for p in ant_len_pts],
            [p[1] for p in ant_len_pts],
            marker="P",
            linewidth=1.6,
            color="#17a2b8",
            label="Мурашиний (Ant)",
        )

    ax_len.set_title("Довжина замкнутого маршруту та нижні межі", fontsize=11.5, fontweight="bold")
    ax_len.set_xlabel("Кількість зупинок вантажівки (n)", fontsize=10)
    ax_len.set_ylabel("Середня сумарна довжина маршруту (ум. од.)", fontsize=10)
    ax_len.set_xticks(ns)
    ax_len.grid(True, linestyle="--", alpha=0.35)
    ax_len.legend(fontsize=8.2, loc="upper left")

    if trials is not None:
        fig.suptitle(
            f"Порівняння алгоритмів маршрутизації (склад → n зупинок → склад; середнє по {trials} випадкових графах)",
            fontsize=12.5,
            fontweight="bold",
        )
    else:
        fig.suptitle(
            "Порівняння алгоритмів маршрутизації (склад → n зупинок → склад)",
            fontsize=12.5,
            fontweight="bold",
        )

    fig.tight_layout(rect=(0, 0, 1, 0.93), pad=2.0)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def plot_lviv_comparison(output_path="results/lviv_comparison_chart.png"):
    """Будує зведену діаграму порівняння методів на датасетах Львова."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from assign import plan_delivery
    from distances import build_graph, create_distance_matrix
    from exact import solve_route_exact
    from io_utils import read_input

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.unicode_minus"] = False

    root = Path(__file__).resolve().parent
    datasets = [
        ("Львів малий\n(16 вершин, 3 авто)", root / "tests" / "data" / "lviv_novaposhta.json"),
        ("Львів великий\n(28 вершин, 6 авто)", root / "tests" / "data" / "lviv_large.json"),
    ]

    greedy_lens = []
    cw_lens = []
    for _, path in datasets:
        data, err = read_input(str(path))
        if err:
            raise ValueError(err)
        dist = create_distance_matrix(build_graph(data))
        _, _, lens_gr, _ = plan_delivery(data, dist, solve_route_exact, using_clark_wright=False)
        _, _, lens_cw, _ = plan_delivery(data, dist, solve_route_exact, using_clark_wright=True)
        greedy_lens.append(sum(lens_gr.values()))
        cw_lens.append(sum(lens_cw.values()))

    stress_data, err = read_input(str(root / "tests" / "data" / "lviv_stress.json"))
    if err:
        raise ValueError(err)
    stress_dist = create_distance_matrix(build_graph(stress_data))
    warehouse = stress_data["warehouse"]

    _, routes_ant, lens_ant, _ = plan_delivery(
        stress_data,
        stress_dist,
        lambda d, s, st: solve_route_ant(d, s, st, params={"n_ants": 10, "n_iterations": 15}),
        using_clark_wright=True,
    )
    _, _, lens_mst, _ = plan_delivery(stress_data, stress_dist, solve_route_mst_approx, using_clark_wright=True)
    _, _, lens_nn, _ = plan_delivery(stress_data, stress_dist, solve_route_nn, using_clark_wright=True)

    stress_mst_lb = sum(lower_bound(stress_dist, warehouse, r[1:-1]) for r in routes_ant.values())
    stress_ot_lb = sum(one_tree_lower_bound(stress_dist, warehouse, r[1:-1]) for r in routes_ant.values())

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.2, 5.6), dpi=180)

    # Ліва панель: Жадібний vs Кларк-Райт
    x_pos = [0, 1]
    width = 0.34
    bars_gr = ax_left.bar(
        [x - width / 2 for x in x_pos],
        greedy_lens,
        width=width,
        color="#dc2626",
        alpha=0.88,
        label="Жадібний розподіл",
    )
    bars_cw = ax_left.bar(
        [x + width / 2 for x in x_pos],
        cw_lens,
        width=width,
        color="#2563eb",
        alpha=0.90,
        label="Метод економій Кларка–Райта",
    )

    for bar in list(bars_gr) + list(bars_cw):
        h = bar.get_height()
        ax_left.text(
            bar.get_x() + bar.get_width() / 2,
            h + 4,
            f"{h:.1f} км",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1e293b",
        )

    for i, (g_val, c_val) in enumerate(zip(greedy_lens, cw_lens)):
        pct = (c_val - g_val) / g_val * 100.0
        ax_left.text(
            i + width / 2,
            c_val / 2,
            f"{pct:.1f}%",
            ha="center",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="white",
        )

    ax_left.set_xticks(x_pos)
    ax_left.set_xticklabels([d[0] for d in datasets], fontsize=9.5)
    ax_left.set_ylabel("Сумарний пробіг автопарку (км)", fontsize=10)
    ax_left.set_ylim(0, max(greedy_lens) * 1.18)
    ax_left.set_title("Ефект групування замовлень (exact маршрути)", fontsize=11.2, fontweight="bold")
    ax_left.grid(axis="y", linestyle="--", alpha=0.35)
    ax_left.legend(fontsize=8.8, loc="upper left")

    # Права панель: Стрес-тест Львова (200 вершин, 240 замовлень)
    stress_labels = [
        "Нижня межа\nMST",
        "Нижня межа\n1-дерево",
        "Мурашиний\n(ant)",
        "Наближення\nMST ×2",
        "Найбл. сусід\n(nn)",
    ]
    stress_vals = [
        stress_mst_lb,
        stress_ot_lb,
        sum(lens_ant.values()),
        sum(lens_mst.values()),
        sum(lens_nn.values()),
    ]
    stress_colors = ["#16a34a", "#0891b2", "#2563eb", "#7c3aed", "#ea580c"]

    bars_s = ax_right.bar(range(len(stress_labels)), stress_vals, width=0.58, color=stress_colors, alpha=0.90)
    for bar in bars_s:
        h = bar.get_height()
        ax_right.text(
            bar.get_x() + bar.get_width() / 2,
            h + 5,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1e293b",
        )

    ax_right.set_xticks(range(len(stress_labels)))
    ax_right.set_xticklabels(stress_labels, fontsize=8.8)
    ax_right.set_ylabel("Сумарний пробіг автопарку (км)", fontsize=10)
    ax_right.set_ylim(0, max(stress_vals) * 1.18)
    ax_right.set_title("Стрес-тест Львова (200 вершин, 240 замовлень, Кларк–Райт)", fontsize=11.2, fontweight="bold")
    ax_right.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Порівняльний аналіз маршрутизації на мережах Львова (Haversine × 1.25)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93), pad=1.8)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def main():
    parser = argparse.ArgumentParser(
        description="Бенчмарк алгоритмів маршрутизації (перебір, Хелд–Карп, Прім MST)."
    )
    parser.add_argument("--min-n", type=int, default=4, help="Мінімальна кількість зупинок (типово 4)")
    parser.add_argument("--max-n", type=int, default=12, help="Максимальна кількість зупинок (типово 12)")
    parser.add_argument("--trials", type=int, default=3, help="Кількість прогонів на кожне n (типово 3)")
    parser.add_argument("--seed", type=int, default=42, help="Початковий seed генератора графів")
    parser.add_argument(
        "--output",
        default="results/benchmark_results.png",
        help="Шлях до файлу з графіком (типово results/benchmark_results.png)",
    )
    parser.add_argument("--no-plot", action="store_true", help="Не будувати PNG-графік")
    parser.add_argument(
        "--lviv-chart",
        action="store_true",
        help="Побудувати зведену діаграму порівняння на датасетах Львова (results/lviv_comparison_chart.png)",
    )
    args = parser.parse_args()

    if args.lviv_chart:
        lviv_chart_path = plot_lviv_comparison()
        print(f"Зведену діаграму по Львову збережено у: {lviv_chart_path}")
        if args.no_plot:
            return

    if args.min_n < 1 or args.max_n < args.min_n:
        raise ValueError("Некоректний діапазон кількості зупинок: min-n <= max-n і min-n >= 1")

    sizes = list(range(args.min_n, args.max_n + 1))
    results = run_benchmark(sizes=sizes, trials=args.trials, seed=args.seed)
    print(format_table(results))

    if not args.no_plot:
        path = plot_benchmark(results, output_path=args.output, trials=args.trials)
        print(f"\nГрафік збережено у: {path}")


if __name__ == "__main__":
    main()
