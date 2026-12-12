"""Візуалізація маршрутів доставки на карті Львова за допомогою matplotlib."""

import argparse
import math
import textwrap
from pathlib import Path

from assign import plan_delivery
from distances import build_graph, create_distance_matrix
from exact import solve_route_brute, solve_route_exact, solve_route_heldkarp
from io_utils import read_input
from mst import lower_bound, one_tree_lower_bound, solve_route_mst_approx
from validator import validate_solution
from heuristics import solve_route_ant, solve_route_nn

TRUCK_COLORS = [
    "#2563eb",  # синій
    "#dc2626",  # червоний
    "#16a34a",  # зелений
    "#9333ea",  # фіолетовий
    "#ea580c",  # помаранчевий
    "#0891b2",  # бірюзовий
]

LVIV_MAP_PATH = Path(__file__).resolve().parent / "tests" / "data" / "lviv_basemap.png"
LVIV_EXTENT = [23.8623046875, 24.169921875, 49.72447918871299, 49.92293545449572]


def get_solver(algorithm_name):
    """Повертає функцію маршрутизації за назвою алгоритму."""
    solvers = {
        "exact": solve_route_exact,
        "brute": solve_route_brute,
        "heldkarp": solve_route_heldkarp,
        "mst_approx": solve_route_mst_approx,
        "nn": solve_route_nn,
        "ant": solve_route_ant
    }

    if algorithm_name not in solvers:
        available = ", ".join(sorted(solvers.keys()))
        raise ValueError(f"Алгоритм '{algorithm_name}' недоступний. Доступні: {available}")
    return solvers[algorithm_name]


def shortest_path_nodes(graph, start, end):
    """Знаходить найкоротший шлях між вершинами в графі доріг (алгоритм Дейкстри)."""
    if start == end:
        return [start]

    distances = {point: math.inf for point in graph}
    parent = {point: None for point in graph}
    unvisited = list(graph.keys())
    if start not in distances or end not in distances:
        return [start, end]

    distances[start] = 0.0

    while unvisited:
        current = min(unvisited, key=lambda point: distances[point])
        if distances[current] == math.inf or current == end:
            break
        unvisited.remove(current)

        for neighbor, weight in graph[current].items():
            cand = distances[current] + weight
            if cand < distances[neighbor]:
                distances[neighbor] = cand
                parent[neighbor] = current

    if parent[end] is None:
        return [start, end]

    path = []
    cur = end
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def expand_route_to_road_path(graph, route):
    """Розгортає маршрут зупинок [S, A, B, S] у повний шлях по ребрах графа доріг."""
    if len(route) <= 1:
        return list(route)

    full_path = [route[0]]
    for i in range(len(route) - 1):
        segment = shortest_path_nodes(graph, route[i], route[i + 1])
        full_path.extend(segment[1:])
    return full_path


def segment_normal(lon1, lat1, lon2, lat2, cos_lat):
    """Повертає одиничний вектор нормалі до ребра з урахуванням широти."""
    dx = (lon2 - lon1) * cos_lat
    dy = lat2 - lat1
    length = math.hypot(dx, dy)
    if length < 1e-12:
        return 0.0, 0.0
    nx = (-dy / length) / cos_lat
    ny = dx / length
    return nx, ny


def generate_map_image(
    data,
    graph,
    dist,
    truck_order_ids,
    truck_routes,
    truck_lengths,
    algorithm_name="exact",
    output_path="results/lviv_routes_map.png",
    show=False,
):
    """Будує карту маршрутів на фоні Львова зі зведенням по вантажівках та зберігає у PNG."""
    coords = data.get("coordinates")
    if not isinstance(coords, dict) or not coords:
        raise ValueError("У вхідному JSON відсутнє поле 'coordinates' із GPS-координатами.")

    missing = [node for node in graph if node not in coords]
    if missing:
        raise ValueError(f"Відсутні координати для вершин: {missing[:5]}")

    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import FancyBboxPatch
    except ImportError as exc:
        raise ImportError(
            "Для візуалізації карти встановіть matplotlib: pip install matplotlib"
        ) from exc

    warehouse = data["warehouse"]
    nodes = list(graph.keys())
    node_count = len(nodes)

    lons = [coords[n]["lon"] for n in nodes]
    lats = [coords[n]["lat"] for n in nodes]
    min_lon, max_lon = min(lons), max(lons)
    min_lat, max_lat = min(lats), max(lats)
    mean_lat = sum(lats) / len(lats)
    cos_lat = max(math.cos(math.radians(mean_lat)), 0.2)

    lon_span = max(max_lon - min_lon, 0.01)
    lat_span = max(max_lat - min_lat, 0.01)
    pad_lon = lon_span * 0.09
    pad_lat = lat_span * 0.09
    base_offset = 0.0045 * max(lon_span * cos_lat, lat_span)

    fig, (ax, ax_info) = plt.subplots(
        1,
        2,
        figsize=(15.5, 9.2),
        gridspec_kw={"width_ratios": [3.05, 1.45]},
        facecolor="#f8fafc",
    )
    ax.set_facecolor("#ffffff")
    ax_info.set_facecolor("#fbfcf8")
    ax_info.axis("off")

    has_basemap = LVIV_MAP_PATH.exists()
    if has_basemap:
        ax.imshow(
            plt.imread(LVIV_MAP_PATH),
            extent=LVIV_EXTENT,
            aspect="auto",
            interpolation="bilinear",
            alpha=0.52,
            zorder=0,
        )

    # 1. Базова дорожня мережа графа
    drawn_edges = set()
    road_count = 0
    for u in graph:
        for v in graph[u]:
            edge_key = (u, v) if u <= v else (v, u)
            if edge_key in drawn_edges:
                continue
            drawn_edges.add(edge_key)
            road_count += 1
            ax.plot(
                [coords[u]["lon"], coords[v]["lon"]],
                [coords[u]["lat"], coords[v]["lat"]],
                color="#64748b" if has_basemap else "#cbd5e1",
                linestyle="--" if has_basemap else "-",
                linewidth=(0.95 if node_count <= 60 else 0.55) if has_basemap else (1.1 if node_count <= 60 else 0.7),
                alpha=(0.40 if node_count <= 60 else 0.25) if has_basemap else (0.85 if node_count <= 60 else 0.55),
                zorder=1,
            )

    order_by_id = {o["id"]: o for o in data["orders"]}
    trucks = data["trucks"]

    # 2. Розгортання маршрутів по дорогах та підрахунок спільних ребер
    expanded_by_truck = {}
    edge_passes = {}
    for truck in trucks:
        tid = truck["id"]
        route = truck_routes[tid]
        if len(route) <= 2:
            expanded_by_truck[tid] = list(route)
            continue
        expanded = expand_route_to_road_path(graph, route)
        expanded_by_truck[tid] = expanded
        for i in range(len(expanded) - 1):
            u, v = expanded[i], expanded[i + 1]
            edge_key = (u, v) if u <= v else (v, u)
            edge_passes.setdefault(edge_key, []).append((tid, i))

    # 3. Малювання маршрутів вантажівок зі зміщенням спільних ребер
    show_arrows = node_count <= 60
    visited_stops = set()
    stop_occurrences = {}

    for t_idx, truck in enumerate(trucks):
        tid = truck["id"]
        color = TRUCK_COLORS[t_idx % len(TRUCK_COLORS)]
        expanded = expanded_by_truck[tid]
        route = truck_routes[tid]
        stops = route[1:-1]

        for step_num, stop_node in enumerate(stops, start=1):
            visited_stops.add(stop_node)
            stop_occurrences.setdefault(stop_node, []).append((t_idx, tid, step_num, color))

        if len(expanded) <= 1:
            continue

        for i in range(len(expanded) - 1):
            u, v = expanded[i], expanded[i + 1]
            if u not in coords or v not in coords:
                continue
            edge_key = (u, v) if u <= v else (v, u)
            passes = edge_passes.get(edge_key, [(tid, i)])
            slot = passes.index((tid, i))
            n_passes = len(passes)
            shift = (slot - (n_passes - 1) / 2.0) * base_offset

            canon_u, canon_v = edge_key
            nx, ny = segment_normal(
                coords[canon_u]["lon"],
                coords[canon_u]["lat"],
                coords[canon_v]["lon"],
                coords[canon_v]["lat"],
                cos_lat,
            )

            x1 = coords[u]["lon"] + nx * shift
            y1 = coords[u]["lat"] + ny * shift
            x2 = coords[v]["lon"] + nx * shift
            y2 = coords[v]["lat"] + ny * shift

            ax.plot(
                [x1, x2],
                [y1, y2],
                color=color,
                linewidth=2.5 if node_count <= 60 else 1.8,
                alpha=0.90,
                solid_capstyle="round",
                zorder=3,
            )

            if show_arrows:
                ax.annotate(
                    "",
                    xy=(x1 + 0.58 * (x2 - x1), y1 + 0.58 * (y2 - y1)),
                    xytext=(x1 + 0.42 * (x2 - x1), y1 + 0.42 * (y2 - y1)),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=color,
                        lw=1.4,
                        mutation_scale=10,
                        shrinkA=0,
                        shrinkB=0,
                    ),
                    zorder=4,
                )

    # 4. Невідвідані вершини
    unvisited = [n for n in nodes if n != warehouse and n not in visited_stops]
    if unvisited:
        ax.scatter(
            [coords[n]["lon"] for n in unvisited],
            [coords[n]["lat"] for n in unvisited],
            s=36 if node_count <= 60 else 16,
            color="#94a3b8",
            edgecolors="#475569",
            linewidths=0.8,
            zorder=5,
        )

    # 5. Зупинки маршрутів (з номером порядку для графів <= 60 вершин)
    badge_offset = 0.0085 * max(lon_span * cos_lat, lat_span)
    for stop_node, entries in stop_occurrences.items():
        base_lon = coords[stop_node]["lon"]
        base_lat = coords[stop_node]["lat"]
        count_here = len(entries)

        for idx_here, (_, _, step_num, color) in enumerate(entries):
            if count_here == 1:
                px, py = base_lon, base_lat
            else:
                angle = 2 * math.pi * idx_here / count_here
                px = base_lon + (badge_offset * math.cos(angle)) / cos_lat
                py = base_lat + badge_offset * math.sin(angle)

            ax.scatter(
                [px],
                [py],
                s=195 if node_count <= 60 else 52,
                color=color,
                edgecolors="white",
                linewidths=1.4 if node_count <= 60 else 0.7,
                zorder=6,
            )
            if node_count <= 60:
                ax.text(
                    px,
                    py,
                    str(step_num),
                    color="white",
                    fontsize=7.5,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    zorder=7,
                )

    # 6. Склад
    ax.scatter(
        [coords[warehouse]["lon"]],
        [coords[warehouse]["lat"]],
        marker="*",
        s=380,
        color="#f59e0b",
        edgecolors="#1e293b",
        linewidths=1.2,
        zorder=8,
    )

    # 7. Підписи вершин
    if node_count <= 35:
        for node in nodes:
            is_wh = node == warehouse
            ax.annotate(
                node,
                xy=(coords[node]["lon"], coords[node]["lat"]),
                xytext=(0, 8 if is_wh else 7),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.0 if is_wh else 7.2,
                fontweight="bold" if is_wh else "normal",
                color="#0f172a",
                bbox=dict(
                    boxstyle="round,pad=0.18",
                    facecolor="#fef3c7" if is_wh else "white",
                    edgecolor="#d97706" if is_wh else "#cbd5e1",
                    alpha=0.90 if is_wh else 0.80,
                    linewidth=0.8 if is_wh else 0.6,
                ),
                zorder=9,
            )
    else:
        ax.annotate(
            warehouse,
            xy=(coords[warehouse]["lon"], coords[warehouse]["lat"]),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="#fef3c7",
                edgecolor="#d97706",
                alpha=0.95,
                linewidth=0.9,
            ),
            zorder=9,
        )

    ax.set_xlim(min_lon - pad_lon, max_lon + pad_lon)
    ax.set_ylim(min_lat - pad_lat, max_lat + pad_lat)
    ax.set_aspect(1.0 / cos_lat)
    ax.grid(True, linestyle="--", alpha=0.20 if has_basemap else 0.35, color="#94a3b8")
    ax.set_xlabel("Довгота (°E)", fontsize=10, color="#334155")
    ax.set_ylabel("Широта (°N)", fontsize=10, color="#334155")
    ax.tick_params(labelsize=8.5, colors="#475569")

    if has_basemap:
        ax.text(
            0.99,
            0.01,
            "© OpenStreetMap contributors",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6.5,
            color="#475569",
            bbox=dict(
                boxstyle="round,pad=0.15",
                facecolor="white",
                edgecolor="none",
                alpha=0.80,
            ),
            zorder=10,
        )

    city_title = data.get("title") or data.get("city", "Карта маршрутів")
    ax.set_title(
        f"{city_title} · алгоритм: {algorithm_name}",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="*",
            color="w",
            label=f"Склад: {warehouse}",
            markerfacecolor="#f59e0b",
            markeredgecolor="#1e293b",
            markersize=12,
        ),
        Line2D([0], [0], color="#cbd5e1", lw=1.6, label="Дороги графа"),
    ]
    if unvisited:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                label="Інші вершини",
                markerfacecolor="#94a3b8",
                markeredgecolor="#475569",
                markersize=7,
            )
        )
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        fontsize=8.2,
        frameon=True,
        facecolor="white",
        edgecolor="#cbd5e1",
        framealpha=0.92,
    )

    # 8. Права інформаційна панель: статистика та маршрути вантажівок
    card = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor="white",
        edgecolor="#cbd5e1",
        linewidth=1.1,
        transform=ax_info.transAxes,
        clip_on=False,
        zorder=0,
    )
    ax_info.add_patch(card)

    y_cur = 0.97
    ax_info.text(
        0.04,
        y_cur,
        "Зведення по маршрутах",
        transform=ax_info.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#0f172a",
        va="top",
    )
    y_cur -= 0.045

    ax_info.text(
        0.04,
        y_cur,
        f"Вершин: {node_count}  |  Доріг: {road_count}\n"
        f"Вантажівок: {len(trucks)}  |  Замовлень: {len(data['orders'])}",
        transform=ax_info.transAxes,
        fontsize=8.6,
        color="#475569",
        va="top",
        linespacing=1.35,
    )
    y_cur -= 0.075

    total_length = 0.0
    total_mst = 0.0
    total_one_tree = 0.0
    step_y = min(0.115, 0.68 / max(len(trucks), 1))

    for t_idx, truck in enumerate(trucks):
        tid = truck["id"]
        color = TRUCK_COLORS[t_idx % len(TRUCK_COLORS)]
        route = truck_routes[tid]
        stops = route[1:-1]
        length = truck_lengths[tid]
        load = sum(order_by_id[oid]["weight"] for oid in truck_order_ids[tid])
        mst_lb = lower_bound(dist, warehouse, stops)
        ot_lb = one_tree_lower_bound(dist, warehouse, stops)

        total_length += length
        total_mst += mst_lb
        total_one_tree += ot_lb

        ax_info.scatter(
            [0.06],
            [y_cur - 0.012],
            s=85,
            color=color,
            transform=ax_info.transAxes,
            zorder=3,
        )
        header_line = (
            f"Вантажівка #{tid} · {load}/{truck['capacity']} кг · "
            f"зупинок: {len(stops)}"
        )
        ax_info.text(
            0.10,
            y_cur,
            header_line,
            transform=ax_info.transAxes,
            fontsize=8.8,
            fontweight="bold",
            color="#0f172a",
            va="top",
        )

        metrics_line = (
            f"Довжина: {length:.2f} км  |  MST: {mst_lb:.2f}  |  1-дер.: {ot_lb:.2f}"
        )
        ax_info.text(
            0.10,
            y_cur - 0.027,
            metrics_line,
            transform=ax_info.transAxes,
            fontsize=8.0,
            color="#334155",
            va="top",
        )

        if stops:
            stops_text = " -> ".join(stops)
            wrapped = textwrap.wrap(stops_text, width=40)
            if len(wrapped) > 2:
                wrapped = [wrapped[0], wrapped[1][:37] + "..."]
            stops_block = "\n".join(wrapped)
        else:
            stops_block = "без замовлень"

        ax_info.text(
            0.10,
            y_cur - 0.052,
            stops_block,
            transform=ax_info.transAxes,
            fontsize=7.4,
            color="#64748b",
            va="top",
            linespacing=1.25,
        )
        y_cur -= step_y

    ratio_mst = f"{total_length / total_mst:.2f}x" if total_mst > 0 else "—"
    ratio_ot = f"{total_length / total_one_tree:.2f}x" if total_one_tree > 0 else "—"

    summary_text = (
        f"Разом по автопарку: {total_length:.2f} км\n"
        f"Нижня межа MST: {total_mst:.2f} км ({ratio_mst})\n"
        f"1-дерево: {total_one_tree:.2f} км ({ratio_ot})"
    )
    ax_info.text(
        0.04,
        0.13,
        summary_text,
        transform=ax_info.transAxes,
        fontsize=8.7,
        fontweight="bold",
        color="#0f172a",
        va="top",
        linespacing=1.4,
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="#f1f5f9",
            edgecolor="#cbd5e1",
            linewidth=0.9,
        ),
    )

    fig.tight_layout(pad=1.6)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    if show:
        plt.show()
    else:
        plt.close(fig)
    return str(out)


def run_and_visualize(
    file_path="tests/data/lviv_novaposhta.json",
    algorithm="exact",
    output_path="results/lviv_routes_map.png",
    show=False,
    assign="clark_wright",
):
    """Запускає маршрутизацію та будує карту."""
    data, error = read_input(file_path)
    if error != "":
        raise ValueError(f"Помилка вхідного файлу: {error}")

    graph = build_graph(data)
    dist = create_distance_matrix(graph)
    solver = get_solver(algorithm)

    truck_order_ids, truck_routes, truck_lengths, unassigned = plan_delivery(
        data, dist, solver, using_clark_wright=(assign == "clark_wright")
    )
    is_valid, messages = validate_solution(
        data, truck_order_ids, truck_routes, truck_lengths, dist
    )

    print(f"Алгоритм: {algorithm} ({assign}) | Сумарна довжина: {sum(truck_lengths.values()):.2f} км")
    print("Валідатор:", "OK" if is_valid else "ПОМИЛКИ", "—", "; ".join(messages))

    saved_path = generate_map_image(
        data=data,
        graph=graph,
        dist=dist,
        truck_order_ids=truck_order_ids,
        truck_routes=truck_routes,
        truck_lengths=truck_lengths,
        algorithm_name=f"{algorithm} ({assign})",
        output_path=output_path,
        show=show,
    )
    print(f"Карту маршрутів збережено у: {saved_path}")
    return {
        "valid": is_valid,
        "truck_order_ids": truck_order_ids,
        "truck_routes": truck_routes,
        "truck_lengths": truck_lengths,
        "unassigned": unassigned,
        "map_path": saved_path,
    }


def main():
    parser = argparse.ArgumentParser(description="Візуалізація маршрутів на карті через matplotlib.")
    parser.add_argument(
        "file",
        nargs="?",
        default="tests/data/lviv_novaposhta.json",
        help="Шлях до JSON-файлу з координатами",
    )
    parser.add_argument("--algorithm", default="exact", help="Алгоритм маршруту")
    parser.add_argument(
        "--assign",
        choices=["clark_wright", "greedy"],
        default="clark_wright",
        help="Метод розподілу замовлень: clark_wright або greedy",
    )
    parser.add_argument("--output", default="results/lviv_routes_map.png", help="Вихідний PNG-файл")
    parser.add_argument("--show", action="store_true", help="Показати вікно matplotlib")
    args = parser.parse_args()
    run_and_visualize(
        args.file,
        algorithm=args.algorithm,
        output_path=args.output,
        show=args.show,
        assign=args.assign,
    )


if __name__ == "__main__":
    main()
