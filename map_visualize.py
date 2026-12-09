"""Інтерактивна візуалізація маршрутів доставки на реальній карті міста (Leaflet + OpenStreetMap).

Запускає повний конвеєр проєкту (io_utils -> distances -> assign -> exact/mst -> validator)
і генерує автономний HTML-файл із картою Львова, вершинами й ребрами спрощеного графа,
кольоровими маршрутами вантажівок, нижніми межами MST та покроковою анімацією руху.
"""

import argparse
import heapq
import json
import math
from pathlib import Path

from assign import plan_delivery
from distances import build_graph, create_distance_matrix
from exact import solve_route_brute, solve_route_exact, solve_route_heldkarp
from io_utils import read_input
from mst import lower_bound, one_tree_lower_bound, prim_mst, solve_route_mst_approx
from validator import validate_solution

try:
    from heuristics import solve_route_ant, solve_route_nn
except ImportError:
    solve_route_nn = None
    solve_route_ant = None


TRUCK_COLORS = [
    "#2563eb",  # синій
    "#dc2626",  # червоний
    "#16a34a",  # зелений
    "#9333ea",  # фіолетовий
    "#ea580c",  # помаранчевий
    "#0891b2",  # бірюзовий
]


def get_solver(algorithm_name):
    """Повертає функцію маршрутизації за назвою алгоритму."""
    solvers = {
        "exact": solve_route_exact,
        "brute": solve_route_brute,
        "heldkarp": solve_route_heldkarp,
        "mst_approx": solve_route_mst_approx,
    }
    if solve_route_nn is not None:
        solvers["nn"] = solve_route_nn
    if solve_route_ant is not None:
        solvers["ant"] = solve_route_ant

    if algorithm_name not in solvers:
        available = ", ".join(sorted(solvers.keys()))
        raise ValueError(
            f"Алгоритм '{algorithm_name}' недоступний. Доступні: {available}"
        )
    return solvers[algorithm_name]


def shortest_path_nodes(graph, start, end):
    """Відновлює послідовність вершин найкоротшого шляху в графі доріг (Дейкстра)."""
    if start == end:
        return [start]

    dist = {start: 0.0}
    parent = {start: None}
    heap = [(0.0, start)]

    while heap:
        cur_d, u = heapq.heappop(heap)
        if cur_d > dist.get(u, math.inf):
            continue
        if u == end:
            break
        for v, w in graph.get(u, {}).items():
            cand = cur_d + w
            if cand < dist.get(v, math.inf):
                dist[v] = cand
                parent[v] = u
                heapq.heappush(heap, (cand, v))

    if end not in parent:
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


def generate_lviv_map_html(
    data,
    graph,
    dist,
    truck_order_ids,
    truck_routes,
    truck_lengths,
    algorithm_name="exact",
    output_path="lviv_routes_map.html",
):
    """Генерує інтерактивну HTML-карту Leaflet із вершинами графа та анімацією маршрутів."""
    coords = data.get("coordinates")
    if not isinstance(coords, dict) or not coords:
        raise ValueError("У вхідному JSON відсутнє поле 'coordinates' із GPS-координатами.")

    warehouse = data["warehouse"]
    order_by_id = {order["id"]: order for order in data["orders"]}

    # Усі вершини графа для відображення на карті
    graph_nodes = []
    for node_name in graph:
        if node_name in coords:
            neighbors = [
                {"to": nb, "distance": round(float(w), 2)}
                for nb, w in sorted(graph[node_name].items())
            ]
            graph_nodes.append(
                {
                    "name": node_name,
                    "lat": coords[node_name]["lat"],
                    "lon": coords[node_name]["lon"],
                    "address": coords[node_name].get("address", ""),
                    "is_warehouse": node_name == warehouse,
                    "neighbors": neighbors,
                }
            )

    # Дорожній граф для фонового шару
    road_segments = []
    for road in data["roads"]:
        u, v, d = road["from"], road["to"], road["distance"]
        if u in coords and v in coords:
            road_segments.append(
                {
                    "from": u,
                    "to": v,
                    "distance": d,
                    "latlngs": [
                        [coords[u]["lat"], coords[u]["lon"]],
                        [coords[v]["lat"], coords[v]["lon"]],
                    ],
                }
            )

    # Дані по кожній вантажівці (включно з покроковими сегментами legs для анімації)
    trucks_payload = []
    total_length = 0.0
    total_mst_lb = 0.0
    total_one_tree_lb = 0.0

    for idx, truck in enumerate(data["trucks"]):
        tid = truck["id"]
        route = truck_routes.get(tid, [warehouse, warehouse])
        length = round(float(truck_lengths.get(tid, 0.0)), 2)
        order_ids = truck_order_ids.get(tid, [])
        stops = route[1:-1]

        load_weight = sum(order_by_id[oid]["weight"] for oid in order_ids if oid in order_by_id)
        mst_lb = round(float(lower_bound(dist, warehouse, stops)), 2) if stops else 0.0
        one_tree_lb = (
            round(float(one_tree_lower_bound(dist, warehouse, stops)), 2) if stops else 0.0
        )

        total_length += length
        total_mst_lb += mst_lb
        total_one_tree_lb += one_tree_lb

        # Ребра MST для опційного шару на карті
        mst_segments = []
        if stops:
            mst_edges, _ = prim_mst(dist, [warehouse] + stops)
            for u, v, w in mst_edges:
                if u in coords and v in coords:
                    mst_segments.append(
                        {
                            "from": u,
                            "to": v,
                            "weight": round(float(w), 2),
                            "latlngs": [
                                [coords[u]["lat"], coords[u]["lon"]],
                                [coords[v]["lat"], coords[v]["lon"]],
                            ],
                        }
                    )

        # Покрокові переїзди (legs) для плавної анімації та індикації кроку
        legs = []
        for step_idx in range(len(route) - 1):
            u = route[step_idx]
            v = route[step_idx + 1]
            seg_nodes = shortest_path_nodes(graph, u, v)
            seg_latlngs = [
                [coords[node]["lat"], coords[node]["lon"]]
                for node in seg_nodes
                if node in coords
            ]
            legs.append(
                {
                    "step": step_idx + 1,
                    "from": u,
                    "to": v,
                    "is_return": step_idx == len(route) - 2,
                    "distance": round(float(dist[u][v]), 2),
                    "nodes": seg_nodes,
                    "latlngs": seg_latlngs,
                }
            )

        expanded_nodes = expand_route_to_road_path(graph, route)
        path_latlngs = [
            [coords[node]["lat"], coords[node]["lon"]]
            for node in expanded_nodes
            if node in coords
        ]

        orders_by_stop = {}
        for oid in order_ids:
            o = order_by_id[oid]
            orders_by_stop.setdefault(o["destination"], []).append(
                {"id": o["id"], "weight": o["weight"]}
            )

        stop_markers = []
        for step_num, stop_name in enumerate(stops, start=1):
            if stop_name in coords:
                stop_markers.append(
                    {
                        "step": step_num,
                        "name": stop_name,
                        "lat": coords[stop_name]["lat"],
                        "lon": coords[stop_name]["lon"],
                        "address": coords[stop_name].get("address", ""),
                        "orders": orders_by_stop.get(stop_name, []),
                    }
                )

        trucks_payload.append(
            {
                "id": tid,
                "color": TRUCK_COLORS[idx % len(TRUCK_COLORS)],
                "capacity": truck["capacity"],
                "load": load_weight,
                "route": route,
                "length": length,
                "mst_lb": mst_lb,
                "one_tree_lb": one_tree_lb,
                "path_latlngs": path_latlngs,
                "legs": legs,
                "stops": stop_markers,
                "mst_segments": mst_segments,
            }
        )

    payload = {
        "city": data.get("city", "Львів"),
        "algorithm": algorithm_name,
        "warehouse": {
            "name": warehouse,
            "lat": coords[warehouse]["lat"],
            "lon": coords[warehouse]["lon"],
            "address": coords[warehouse].get("address", ""),
        },
        "nodes": graph_nodes,
        "roads": road_segments,
        "trucks": trucks_payload,
        "totals": {
            "length": round(total_length, 2),
            "mst_lb": round(total_mst_lb, 2),
            "one_tree_lb": round(total_one_tree_lb, 2),
        },
    }

    payload_json = json.dumps(payload, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="uk">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Оптимальна доставка замовлень — {payload["city"]} (Нова Пошта)</title>
  <link
    rel="stylesheet"
    href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"
    crossorigin=""
  />
  <script
    src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"
    crossorigin=""
  ></script>
  <style>
    * {{ box-sizing: border-box; }}
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
    #map {{
      width: 100%;
      height: 100%;
    }}
    .summary-panel {{
      position: fixed;
      top: 14px;
      left: 56px;
      z-index: 1000;
      background: rgba(255, 255, 255, 0.96);
      backdrop-filter: blur(6px);
      border: 1px solid #d1d5db;
      border-radius: 10px;
      padding: 12px 14px;
      width: 350px;
      max-height: calc(100vh - 110px);
      overflow-y: auto;
      box-shadow: 0 6px 20px rgba(0, 0, 0, 0.12);
      font-size: 13px;
      color: #1f2937;
      line-height: 1.4;
    }}
    .summary-panel h2 {{
      margin: 0 0 4px 0;
      font-size: 15px;
      color: #111827;
    }}
    .summary-meta {{
      font-size: 12px;
      color: #4b5563;
      margin-bottom: 8px;
      padding-bottom: 8px;
      border-bottom: 1px solid #e5e7eb;
    }}
    .truck-card {{
      margin-bottom: 8px;
      padding: 7px 9px;
      border-radius: 7px;
      background: #f9fafb;
      border-left: 4px solid #2563eb;
      transition: box-shadow 0.2s ease, background 0.2s ease;
    }}
    .truck-card.active {{
      background: #ffffff;
      box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
    }}
    .truck-title {{
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .truck-sub {{
      font-size: 11.5px;
      color: #4b5563;
      margin-top: 2px;
    }}
    .truck-step-line {{
      font-size: 11.5px;
      margin-top: 5px;
      padding: 4px 6px;
      border-radius: 5px;
      background: #eef2f7;
      color: #111827;
      font-weight: 500;
    }}
    .progress-track {{
      width: 100%;
      height: 5px;
      background: #e5e7eb;
      border-radius: 999px;
      margin-top: 5px;
      overflow: hidden;
    }}
    .progress-fill {{
      height: 100%;
      width: 0%;
      border-radius: 999px;
      transition: width 0.08s linear;
    }}
    .totals-box {{
      margin-top: 8px;
      padding-top: 8px;
      border-top: 1px solid #e5e7eb;
      font-size: 12px;
    }}

    /* Панель керування анімацією */
    .anim-bar {{
      position: fixed;
      bottom: 18px;
      left: 50%;
      transform: translateX(-50%);
      z-index: 1000;
      display: flex;
      align-items: center;
      gap: 8px;
      flex-wrap: wrap;
      background: rgba(17, 24, 39, 0.94);
      color: #f9fafb;
      padding: 9px 14px;
      border-radius: 12px;
      box-shadow: 0 8px 24px rgba(0, 0, 0, 0.28);
      font-size: 12.5px;
    }}
    .anim-bar button {{
      border: none;
      border-radius: 7px;
      padding: 6px 11px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      color: #ffffff;
      background: #2563eb;
      transition: background 0.15s ease, transform 0.1s ease;
    }}
    .anim-bar button:hover {{ background: #1d4ed8; }}
    .anim-bar button:active {{ transform: scale(0.97); }}
    .anim-bar button.secondary {{ background: #374151; }}
    .anim-bar button.secondary:hover {{ background: #4b5563; }}
    .anim-bar select {{
      background: #1f2937;
      color: #f9fafb;
      border: 1px solid #4b5563;
      border-radius: 6px;
      padding: 5px 8px;
      font-size: 12px;
    }}
    .anim-label {{
      color: #d1d5db;
      font-size: 12px;
    }}

    /* Маркери */
    .stop-badge {{
      display: flex;
      align-items: center;
      justify-content: center;
      width: 24px;
      height: 24px;
      border-radius: 50%;
      color: #ffffff;
      font-weight: 700;
      font-size: 12px;
      border: 2px solid #ffffff;
      box-shadow: 0 2px 6px rgba(0, 0, 0, 0.35);
      transition: transform 0.25s ease, opacity 0.25s ease, box-shadow 0.25s ease;
    }}
    .stop-badge.pending {{
      opacity: 0.45;
      transform: scale(0.86);
    }}
    .stop-badge.visited {{
      opacity: 1;
      transform: scale(1.06);
      box-shadow: 0 0 0 4px rgba(255, 255, 255, 0.75), 0 2px 8px rgba(0, 0, 0, 0.4);
    }}
    .warehouse-badge {{
      display: flex;
      align-items: center;
      justify-content: center;
      width: 32px;
      height: 32px;
      border-radius: 8px;
      background: #111827;
      color: #fbbf24;
      font-weight: 800;
      font-size: 14px;
      border: 2.5px solid #fbbf24;
      box-shadow: 0 3px 10px rgba(0, 0, 0, 0.45);
    }}
    .truck-mover {{
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 2px;
      padding: 3px 7px;
      border-radius: 999px;
      color: #ffffff;
      font-weight: 800;
      font-size: 11.5px;
      border: 2px solid #ffffff;
      box-shadow: 0 3px 12px rgba(0, 0, 0, 0.45);
      white-space: nowrap;
    }}
    .graph-node-dot {{
      width: 10px;
      height: 10px;
      border-radius: 50%;
      background: #ffffff;
      border: 2.5px solid #374151;
      box-shadow: 0 1px 4px rgba(0, 0, 0, 0.3);
    }}
    .graph-node-label {{
      background: rgba(255, 255, 255, 0.9);
      border: 1px solid #cbd5e1;
      border-radius: 4px;
      padding: 1px 5px;
      font-size: 10.5px;
      font-weight: 600;
      color: #1f2937;
      box-shadow: 0 1px 3px rgba(0, 0, 0, 0.12);
    }}
  </style>
</head>
<body>
  <div id="map"></div>
  <div class="summary-panel" id="summary"></div>
  <div class="anim-bar">
    <button id="btnPlay">▶ Старт анімації</button>
    <button id="btnStep" class="secondary">⏭ +1 крок</button>
    <button id="btnReset" class="secondary">⏮ Спочатку</button>
    <span class="anim-label">Швидкість:</span>
    <select id="speedSelect">
      <option value="0.6">0.5×</option>
      <option value="1.2" selected>1×</option>
      <option value="2.4">2×</option>
      <option value="4.5">4×</option>
    </select>
    <span class="anim-label">Режим:</span>
    <select id="modeSelect">
      <option value="parallel" selected>Усі вантажівки разом</option>
      <option value="sequential">По черзі (1 → 2 → 3)</option>
    </select>
  </div>

  <script>
    const DATA = {payload_json};

    const esriStreetLayer = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{{z}}/{{y}}/{{x}}",
      {{ maxZoom: 19, attribution: "Tiles &copy; Esri" }}
    );

    const esriGrayLayer = L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{{z}}/{{y}}/{{x}}",
      {{ maxZoom: 16, attribution: "Tiles &copy; Esri" }}
    );

    const osmLayer = L.tileLayer("https://tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png", {{
      maxZoom: 19,
      attribution: "&copy; OpenStreetMap contributors"
    }});

    const map = L.map("map", {{
      center: [49.832, 24.015],
      zoom: 12,
      layers: [esriStreetLayer]
    }});

    const allBounds = [];

    // 1. Спрощена мережа доріг (ребра графа)
    const roadsGroup = L.layerGroup();
    DATA.roads.forEach((road) => {{
      const line = L.polyline(road.latlngs, {{
        color: "#475569",
        weight: 2.2,
        opacity: 0.45,
        dashArray: "5, 6"
      }});
      line.bindTooltip(`${{road.from}} ↔ ${{road.to}}: ${{road.distance}} км`, {{ sticky: true }});
      line.addTo(roadsGroup);
    }});
    roadsGroup.addTo(map);

    // 2. Усі вершини графа на карті з постійними підписами
    const verticesGroup = L.layerGroup();
    DATA.nodes.forEach((node) => {{
      const dotIcon = L.divIcon({{
        className: "",
        html: `<div class="graph-node-dot"></div>`,
        iconSize: [10, 10],
        iconAnchor: [5, 5]
      }});
      const neighborsHtml = node.neighbors
        .map((n) => `• ${{n.to}} — ${{n.distance}} км`)
        .join("<br/>");
      const m = L.marker([node.lat, node.lon], {{ icon: dotIcon, zIndexOffset: 200 }});
      m.bindPopup(
        `<b>Вершина графа: ${{node.name}}</b><br/>` +
        `${{node.address}}<br/>` +
        `<i>Координати: ${{node.lat.toFixed(5)}}, ${{node.lon.toFixed(5)}}</i>` +
        `<hr style="margin:5px 0;border:none;border-top:1px solid #e5e7eb;"/>` +
        `<b>Прямі дороги (${{node.neighbors.length}}):</b><br/>${{neighborsHtml}}`
      );
      m.bindTooltip(node.name, {{
        permanent: true,
        direction: "right",
        offset: [14, 0],
        className: "graph-node-label"
      }});
      m.addTo(verticesGroup);
      allBounds.push([node.lat, node.lon]);
    }});
    verticesGroup.addTo(map);

    // 3. Шар MST (нижня межа Пріма)
    const mstGroup = L.layerGroup();

    const overlays = {{
      "Вершини графа (16 точок)": verticesGroup,
      "Спрощена мережа доріг": roadsGroup,
      "MST (нижня межа Пріма)": mstGroup
    }};

    // 4. Стан і шари кожної вантажівки для анімації
    const truckStates = [];

    function distGeo(a, b) {{
      const dLat = b[0] - a[0];
      const dLon = (b[1] - a[1]) * Math.cos((a[0] * Math.PI) / 180);
      return Math.sqrt(dLat * dLat + dLon * dLon);
    }}

    function buildLegMetrics(leg) {{
      const pts = leg.latlngs;
      const segLens = [];
      let total = 0;
      for (let i = 0; i < pts.length - 1; i++) {{
        const len = distGeo(pts[i], pts[i + 1]);
        segLens.push(len);
        total += len;
      }}
      return {{ pts, segLens, total: Math.max(total, 1e-9) }};
    }}

    function interpolateAlongLeg(metrics, t) {{
      const clamped = Math.max(0, Math.min(1, t));
      const target = clamped * metrics.total;
      let acc = 0;
      const trail = [metrics.pts[0]];
      for (let i = 0; i < metrics.segLens.length; i++) {{
        const seg = metrics.segLens[i];
        if (acc + seg >= target || i === metrics.segLens.length - 1) {{
          const localT = seg > 0 ? Math.max(0, Math.min(1, (target - acc) / seg)) : 1;
          const p0 = metrics.pts[i];
          const p1 = metrics.pts[i + 1];
          const cur = [
            p0[0] + (p1[0] - p0[0]) * localT,
            p0[1] + (p1[1] - p0[1]) * localT
          ];
          trail.push(cur);
          return {{ pos: cur, trail }};
        }}
        acc += seg;
        trail.push(metrics.pts[i + 1]);
      }}
      const last = metrics.pts[metrics.pts.length - 1];
      return {{ pos: last, trail: metrics.pts.slice() }};
    }}

    DATA.trucks.forEach((truck) => {{
      const truckGroup = L.layerGroup();

      // Фоновий повний маршрут (напівпрозорий)
      const ghostLine = L.polyline(truck.path_latlngs, {{
        color: truck.color,
        weight: 4,
        opacity: 0.28
      }});
      ghostLine.bindPopup(
        `<b>Вантажівка #${{truck.id}}</b><br/>` +
        `Довжина: <b>${{truck.length}} км</b><br/>` +
        `Завантаження: ${{truck.load}} / ${{truck.capacity}} кг<br/>` +
        `Маршрут: ${{truck.route.join(" → ")}}`
      );
      ghostLine.addTo(truckGroup);

      // Активний пройдений слід під час анімації
      const activeLine = L.polyline([], {{
        color: truck.color,
        weight: 5,
        opacity: 0.95
      }}).addTo(truckGroup);

      // Маркери зупинок
      const stopMarkersByStep = {{}};
      truck.stops.forEach((stop) => {{
        const icon = L.divIcon({{
          className: "",
          html: `<div class="stop-badge" id="badge-${{truck.id}}-${{stop.step}}" style="background:${{truck.color}}">${{stop.step}}</div>`,
          iconSize: [24, 24],
          iconAnchor: [12, 12]
        }});
        const ordersHtml = stop.orders
          .map((o) => `Замовлення #${{o.id}} (${{o.weight}} кг)`)
          .join("<br/>");
        const marker = L.marker([stop.lat, stop.lon], {{ icon, zIndexOffset: 500 }});
        marker.bindPopup(
          `<b>${{stop.name}}</b><br/>` +
          `${{stop.address}}<br/><hr style="margin:5px 0;border:none;border-top:1px solid #e5e7eb;"/>` +
          `Вантажівка #${{truck.id}} · Крок №${{stop.step}}<br/>` +
          `${{ordersHtml}}`
        );
        marker.addTo(truckGroup);
        stopMarkersByStep[stop.step] = marker;
        allBounds.push([stop.lat, stop.lon]);
      }});

      // Рухома іконка вантажівки
      const moverIcon = L.divIcon({{
        className: "",
        html: `<div class="truck-mover" style="background:${{truck.color}}">🚚 #${{truck.id}}</div>`,
        iconSize: [52, 24],
        iconAnchor: [26, 12]
      }});
      const mover = L.marker([DATA.warehouse.lat, DATA.warehouse.lon], {{
        icon: moverIcon,
        zIndexOffset: 900
      }}).addTo(truckGroup);

      // Ребра MST
      truck.mst_segments.forEach((seg) => {{
        const mstLine = L.polyline(seg.latlngs, {{
          color: truck.color,
          weight: 2.8,
          opacity: 0.85,
          dashArray: "2, 7"
        }});
        mstLine.bindTooltip(`MST Вантажівка #${{truck.id}}: ${{seg.from}} — ${{seg.to}} (${{seg.weight}} км)`);
        mstLine.addTo(mstGroup);
      }});

      truckGroup.addTo(map);
      overlays[`Вантажівка #${{truck.id}} (${{truck.length}} км)`] = truckGroup;

      truckStates.push({{
        truck,
        legMetrics: truck.legs.map(buildLegMetrics),
        ghostLine,
        activeLine,
        mover,
        legIdx: 0,
        legProgress: 0,
        finished: truck.legs.length === 0
      }});
    }});

    // 5. Склад (депо)
    const wh = DATA.warehouse;
    const whIcon = L.divIcon({{
      className: "",
      html: `<div class="warehouse-badge">S</div>`,
      iconSize: [32, 32],
      iconAnchor: [16, 16]
    }});
    L.marker([wh.lat, wh.lon], {{ icon: whIcon, zIndexOffset: 1000 }})
      .bindPopup(`<b>${{wh.name}}</b><br/>${{wh.address}}<br/><i>Головний склад відправлення</i>`)
      .addTo(map);
    allBounds.push([wh.lat, wh.lon]);

    if (allBounds.length > 0) {{
      map.fitBounds(allBounds, {{ padding: [65, 65] }});
    }}

    L.control.layers(
      {{
        "Карта вулиць (Esri)": esriStreetLayer,
        "Світла мінімалістична (Esri)": esriGrayLayer,
        "OpenStreetMap": osmLayer
      }},
      overlays,
      {{ collapsed: false }}
    ).addTo(map);

    // 6. Панель зведення з індикаторами кроків
    const summaryEl = document.getElementById("summary");
    const cardsHtml = DATA.trucks.map((t) => `
      <div class="truck-card" id="card-${{t.id}}" style="border-left-color:${{t.color}}">
        <div class="truck-title">
          <span>Вантажівка #${{t.id}}</span>
          <span>${{t.length}} км</span>
        </div>
        <div class="truck-sub">
          Зупинок: ${{t.stops.length}} · Вага: ${{t.load}}/${{t.capacity}} кг<br/>
          MST: ${{t.mst_lb}} км · 1-дерево: ${{t.one_tree_lb}} км
        </div>
        <div class="truck-step-line" id="step-${{t.id}}">Готова на складі (крок 0 / ${{t.legs.length}})</div>
        <div class="progress-track">
          <div class="progress-fill" id="prog-${{t.id}}" style="background:${{t.color}}"></div>
        </div>
      </div>
    `).join("");

    summaryEl.innerHTML = `
      <h2>Доставка Нова Пошта · ${{DATA.city}}</h2>
      <div class="summary-meta">
        Склад: <b>${{wh.name}}</b><br/>
        Алгоритм: <b>${{DATA.algorithm}}</b> · Вершин у графі: <b>${{DATA.nodes.length}}</b>
      </div>
      ${{cardsHtml}}
      <div class="totals-box">
        <b>Разом по автопарку:</b> ${{DATA.totals.length}} км<br/>
        Сума нижніх меж (MST): ${{DATA.totals.mst_lb}} км<br/>
        Сума 1-дерев: ${{DATA.totals.one_tree_lb}} км
      </div>
    `;

    // 7. Логіка анімації
    let isPlaying = false;
    let lastTs = null;
    let rafId = null;

    const btnPlay = document.getElementById("btnPlay");
    const btnStep = document.getElementById("btnStep");
    const btnReset = document.getElementById("btnReset");
    const speedSelect = document.getElementById("speedSelect");
    const modeSelect = document.getElementById("modeSelect");

    function renderTruckState(st) {{
      const t = st.truck;
      const totalLegs = t.legs.length;
      const stepEl = document.getElementById(`step-${{t.id}}`);
      const progEl = document.getElementById(`prog-${{t.id}}`);
      const cardEl = document.getElementById(`card-${{t.id}}`);

      // Зібрати пройдений слід
      const trail = [];
      let coveredKm = 0;

      for (let i = 0; i < st.legIdx && i < totalLegs; i++) {{
        const pts = t.legs[i].latlngs;
        if (trail.length === 0) {{
          trail.push(...pts);
        }} else {{
          trail.push(...pts.slice(1));
        }}
        coveredKm += t.legs[i].distance;
      }}

      let currentPos = [wh.lat, wh.lon];
      if (!st.finished && st.legIdx < totalLegs) {{
        const leg = t.legs[st.legIdx];
        const interp = interpolateAlongLeg(st.legMetrics[st.legIdx], st.legProgress);
        currentPos = interp.pos;
        if (trail.length === 0) {{
          trail.push(...interp.trail);
        }} else {{
          trail.push(...interp.trail.slice(1));
        }}
        coveredKm += leg.distance * st.legProgress;

        if (st.legIdx === 0 && st.legProgress === 0) {{
          stepEl.textContent = `Готова на складі (крок 0 / ${{totalLegs}})`;
          cardEl.classList.remove("active");
        }} else {{
          const label = leg.is_return ? "Повернення" : `Крок ${{leg.step}}/${{totalLegs}}`;
          stepEl.textContent = `${{label}}: ${{leg.from}} → ${{leg.to}} (${{coveredKm.toFixed(1)}} / ${{t.length}} км)`;
          cardEl.classList.add("active");
        }}
      }} else {{
        currentPos = [wh.lat, wh.lon];
        coveredKm = t.length;
        stepEl.textContent = `✓ Завершила маршрут (${{t.length}} км)`;
        cardEl.classList.remove("active");
      }}

      st.activeLine.setLatLngs(trail);
      st.mover.setLatLng(currentPos);

      const pct = t.length > 0 ? Math.min(100, (coveredKm / t.length) * 100) : 100;
      progEl.style.width = `${{pct.toFixed(1)}}%`;

      // Оновити бейджі зупинок (відвідані / очікують)
      t.stops.forEach((stop) => {{
        const el = document.getElementById(`badge-${{t.id}}-${{stop.step}}`);
        if (!el) return;
        const reached = st.finished || st.legIdx >= stop.step;
        el.classList.toggle("visited", reached);
        el.classList.toggle("pending", !reached && (st.legIdx > 0 || st.legProgress > 0 || isPlaying));
      }});
    }}

    function resetAnimation() {{
      isPlaying = false;
      lastTs = null;
      if (rafId) cancelAnimationFrame(rafId);
      btnPlay.textContent = "▶ Старт анімації";
      truckStates.forEach((st) => {{
        st.legIdx = 0;
        st.legProgress = 0;
        st.finished = st.truck.legs.length === 0;
        renderTruckState(st);
      }});
    }}

    function advanceTruck(st, dtSec, speed) {{
      if (st.finished) return;
      const leg = st.truck.legs[st.legIdx];
      // Швидкість пропорційна відстані (~4.5 км/с при 1x)
      const kmPerSec = 4.5 * speed;
      const legDuration = Math.max(0.45, leg.distance / kmPerSec);
      st.legProgress += dtSec / legDuration;
      if (st.legProgress >= 1) {{
        st.legIdx += 1;
        st.legProgress = 0;
        if (st.legIdx >= st.truck.legs.length) {{
          st.finished = true;
        }}
      }}
    }}

    function tick(ts) {{
      if (!isPlaying) return;
      if (lastTs === null) lastTs = ts;
      const dtSec = Math.min(0.1, (ts - lastTs) / 1000);
      lastTs = ts;

      const speed = parseFloat(speedSelect.value);
      const mode = modeSelect.value;

      if (mode === "sequential") {{
        const current = truckStates.find((s) => !s.finished);
        if (current) {{
          advanceTruck(current, dtSec, speed);
          renderTruckState(current);
        }}
      }} else {{
        truckStates.forEach((st) => {{
          advanceTruck(st, dtSec, speed);
          renderTruckState(st);
        }});
      }}

      if (truckStates.every((s) => s.finished)) {{
        isPlaying = false;
        btnPlay.textContent = "↻ Повторити";
        return;
      }}
      rafId = requestAnimationFrame(tick);
    }}

    btnPlay.addEventListener("click", () => {{
      if (truckStates.every((s) => s.finished)) {{
        resetAnimation();
      }}
      isPlaying = !isPlaying;
      if (isPlaying) {{
        lastTs = null;
        btnPlay.textContent = "⏸ Пауза";
        truckStates.forEach(renderTruckState);
        rafId = requestAnimationFrame(tick);
      }} else {{
        btnPlay.textContent = "▶ Продовжити";
        if (rafId) cancelAnimationFrame(rafId);
      }}
    }});

    btnStep.addEventListener("click", () => {{
      isPlaying = false;
      if (rafId) cancelAnimationFrame(rafId);
      btnPlay.textContent = "▶ Продовжити";

      const mode = modeSelect.value;
      if (mode === "sequential") {{
        const current = truckStates.find((s) => !s.finished);
        if (current) {{
          current.legIdx += 1;
          current.legProgress = 0;
          if (current.legIdx >= current.truck.legs.length) current.finished = true;
          renderTruckState(current);
        }}
      }} else {{
        truckStates.forEach((st) => {{
          if (!st.finished) {{
            st.legIdx += 1;
            st.legProgress = 0;
            if (st.legIdx >= st.truck.legs.length) st.finished = true;
            renderTruckState(st);
          }}
        }});
      }}
      if (truckStates.every((s) => s.finished)) {{
        btnPlay.textContent = "↻ Повторити";
      }}
    }});

    btnReset.addEventListener("click", resetAnimation);

    // Початкове відображення
    resetAnimation();
  </script>
</body>
</html>
"""
    out = Path(output_path)
    out.write_text(html, encoding="utf-8")
    return str(out)


def run_and_visualize(
    file_path="tests/data/lviv_novaposhta.json",
    algorithm="exact",
    output_path="lviv_routes_map.html",
):
    """Запускає повний цикл: читання -> Дейкстра -> розподіл -> маршрути -> валідатор -> карта."""
    data, error = read_input(file_path)
    if error != "":
        raise ValueError(f"Помилка вхідного файлу: {error}")

    graph = build_graph(data)
    dist = create_distance_matrix(graph)
    solver = get_solver(algorithm)

    truck_order_ids, truck_routes, truck_lengths, unassigned = plan_delivery(
        data, dist, solver
    )
    is_valid, messages = validate_solution(
        data, truck_order_ids, truck_routes, truck_lengths, dist
    )

    warehouse = data["warehouse"]
    order_by_id = {o["id"]: o for o in data["orders"]}
    truck_by_id = {t["id"]: t for t in data["trucks"]}

    print(f"=== Оптимальна доставка ({data.get('city', 'Місто')}) · алгоритм: {algorithm} ===")
    total_len = 0.0
    for truck in data["trucks"]:
        tid = truck["id"]
        route = truck_routes[tid]
        length = truck_lengths[tid]
        total_len += length
        stops = route[1:-1]
        load = sum(order_by_id[oid]["weight"] for oid in truck_order_ids[tid])
        lb = lower_bound(dist, warehouse, stops)
        ot = one_tree_lower_bound(dist, warehouse, stops)
        print(
            f"\nВантажівка #{tid} (вага {load}/{truck_by_id[tid]['capacity']} кг, зупинок: {len(stops)}):"
        )
        print("  Маршрут:", " -> ".join(route))
        print(f"  Довжина: {length:.2f} км | MST межа: {lb:.2f} км | 1-дерево: {ot:.2f} км")

    print(f"\nСумарна довжина по всіх вантажівках: {total_len:.2f} км")
    if unassigned:
        print("Нерозподілені замовлення:", unassigned)
    print("Валідатор:", "OK" if is_valid else "ПОМИЛКИ", "—", "; ".join(messages))

    saved_path = generate_lviv_map_html(
        data=data,
        graph=graph,
        dist=dist,
        truck_order_ids=truck_order_ids,
        truck_routes=truck_routes,
        truck_lengths=truck_lengths,
        algorithm_name=algorithm,
        output_path=output_path,
    )
    print(f"Інтерактивну карту збережено у: {saved_path}")
    return {
        "valid": is_valid,
        "truck_order_ids": truck_order_ids,
        "truck_routes": truck_routes,
        "truck_lengths": truck_lengths,
        "unassigned": unassigned,
        "map_path": saved_path,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Запуск маршрутизації та інтерактивна візуалізація на карті (Leaflet)."
    )
    parser.add_argument(
        "file",
        nargs="?",
        default="tests/data/lviv_novaposhta.json",
        help="Шлях до JSON-файлу з координатами (типово tests/data/lviv_novaposhta.json)",
    )
    parser.add_argument(
        "--algorithm",
        default="exact",
        help="Алгоритм маршруту: exact, brute, heldkarp, mst_approx (та nn/ant за наявності heuristics.py)",
    )
    parser.add_argument(
        "--output",
        default="lviv_routes_map.html",
        help="Шлях до вихідного HTML-файлу карти (типово lviv_routes_map.html)",
    )
    args = parser.parse_args()
    run_and_visualize(args.file, algorithm=args.algorithm, output_path=args.output)


if __name__ == "__main__":
    main()
