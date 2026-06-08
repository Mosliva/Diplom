# -*- coding: utf-8 -*-
"""
program.py

Программа рассчитывает скорость прохождения сегментов графа по точкам треков.

Что делает программа:
- берет входные данные из папки input и/или из папки с таблицами треков;
- читает линейный граф из input/graph.gpkg;
- читает точки треков одним из двух способов:
    1) из готового input/all.gpkg;
    2) из всех CSV/XLS/XLSX-файлов в папке треки и объединяет их сама;
- при объединении таблиц добавляет поля layer и path, как при объединении слоев в QGIS;
- проверяет, что оба слоя находятся в CRS EPSG:3857;
- привязывает точки треков к ближайшим сегментам графа;
- для каждого трека сортирует точки по времени;
- выделяет непрерывные проходы по одному seg_id;
- для каждого прохода считает время входа, время выхода, расстояние, направление и скорость;
- агрегирует скорости по seg_id, часу и направлению;
- сохраняет результат в output/result.gpkg.

Стандартный вход:
    input/all.gpkg
    input/graph.gpkg

Альтернативный вход без all.gpkg:
    треки/*.csv
    треки/*.xlsx
    input/graph.gpkg

Выход:
    output/result.gpkg

Установка зависимостей:
    pip install geopandas shapely pyogrio rtree pandas numpy openpyxl

Запуск с готовым all.gpkg:
    python program.py

Запуск с объединением таблиц из папки треки:
    python program.py --tracks-dir "треки"

Если координаты X/Y в таблицах уже в EPSG:3857:
    python program.py --tracks-dir "треки" --tracks-crs EPSG:3857

Запуск с большим радиусом привязки:
    python program.py --tracks-dir "треки" --tol-m 100

Если координаты в таблицах называются не X и Y:
    python program.py --tracks-dir "треки" --x-field X --y-field Y
"""

import argparse
import os
from collections import defaultdict
from pathlib import Path

import geopandas as gpd
import pandas as pd


# ----------------------------
# Вспомогательные функции
# ----------------------------
def as_int(v):
    if pd.isna(v):
        return None
    try:
        return int(v)
    except Exception:
        try:
            return int(float(str(v).replace(",", ".")))
        except Exception:
            return None


def parse_datetime_from_fields(row, date_field, hour_field, min_field, sec_field):
    """Парсит дату вида dd.mm.yyyy + часы/минуты/секунды."""
    if date_field not in row:
        return None

    date_val = row[date_field]
    if pd.isna(date_val):
        return None

    s = str(date_val).strip()
    parts = s.split(".")
    if len(parts) != 3:
        return None

    try:
        dd, mm, yy = parts
        h = as_int(row[hour_field])
        m = as_int(row[min_field])
        sec = as_int(row[sec_field])

        if None in (h, m, sec):
            return None
        if not (0 <= h <= 23 and 0 <= m <= 59 and 0 <= sec <= 59):
            return None

        return pd.Timestamp(
            year=int(yy),
            month=int(mm),
            day=int(dd),
            hour=h,
            minute=m,
            second=sec,
        )
    except Exception:
        return None


def ensure_epsg_3857(gdf, name):
    if gdf.crs is None:
        raise RuntimeError(f"У слоя '{name}' не задан CRS. Ожидаю EPSG:3857.")

    epsg = gdf.crs.to_epsg()
    if epsg != 3857:
        raise RuntimeError(f"CRS слоя '{name}' = {gdf.crs}, ожидаю EPSG:3857.")


def is_point_geometry(gdf):
    geom_types = set(gdf.geometry.geom_type.dropna().unique())
    return geom_types.issubset({"Point", "MultiPoint"})


def is_line_geometry(gdf):
    geom_types = set(gdf.geometry.geom_type.dropna().unique())
    return geom_types.issubset({"LineString", "MultiLineString"})


def find_input_file(input_dir, candidates):
    input_dir = Path(input_dir)
    for name in candidates:
        p = input_dir / name
        if p.exists():
            return p
    return None


def remove_existing_gpkg(path):
    path = Path(path)
    if path.exists():
        path.unlink()


def normalize_number_series(series):
    """Преобразует числовой столбец, где десятичный разделитель может быть запятой."""
    return pd.to_numeric(
        series.astype(str).str.replace(",", ".", regex=False),
        errors="coerce",
    )


# ----------------------------
# Чтение входных данных
# ----------------------------
def read_vector(path, layer=None):
    path = Path(path)
    if not path.exists():
        raise RuntimeError(f"Файл не найден: {path}")

    print(f"Читаю файл: {path}", flush=True)

    if layer:
        print(f"  слой: {layer}", flush=True)
        gdf = gpd.read_file(path, layer=layer)
    else:
        gdf = gpd.read_file(path)

    print(f"  прочитано объектов: {len(gdf)}", flush=True)
    return gdf


def read_csv_safely(path):
    """Читает CSV с автоопределением разделителя и запасными кодировками."""
    try:
        return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, sep=None, engine="python", encoding="cp1251")


def read_tracks_from_tables_folder(
    tracks_dir,
    x_field="X",
    y_field="Y",
    crs="EPSG:4326",
    target_crs="EPSG:3857",
):
    """
    Читает все CSV/XLS/XLSX-файлы из папки с треками и объединяет их
    в один точечный GeoDataFrame.

    Это аналог объединения слоев в QGIS:
    - каждый файл становится отдельным треком;
    - добавляются поля layer и path;
    - точки создаются по координатам X/Y.
    """
    tracks_dir = Path(tracks_dir)

    if not tracks_dir.exists():
        raise RuntimeError(f"Папка с треками не найдена: {tracks_dir}")

    files = []
    files.extend(sorted(tracks_dir.glob("*.csv")))
    files.extend(sorted(tracks_dir.glob("*.xlsx")))
    files.extend(sorted(tracks_dir.glob("*.xls")))

    if not files:
        raise RuntimeError(f"В папке {tracks_dir} не найдены CSV/XLS/XLSX-файлы.")

    all_parts = []

    print(f"Читаю табличные треки из папки: {tracks_dir}", flush=True)
    print(f"Найдено файлов: {len(files)}", flush=True)

    for i, path in enumerate(files, start=1):
        print(f"  [{i}/{len(files)}] {path.name}", flush=True)

        if path.suffix.lower() == ".csv":
            df = read_csv_safely(path)
        else:
            df = pd.read_excel(path)

        df.columns = [str(c).strip() for c in df.columns]

        if x_field not in df.columns:
            raise RuntimeError(f"В файле {path.name} нет поля X: '{x_field}'. Поля файла: {list(df.columns)}")

        if y_field not in df.columns:
            raise RuntimeError(f"В файле {path.name} нет поля Y: '{y_field}'. Поля файла: {list(df.columns)}")

        df = df.copy()
        df[x_field] = normalize_number_series(df[x_field])
        df[y_field] = normalize_number_series(df[y_field])

        before = len(df)
        df = df[df[x_field].notna() & df[y_field].notna()].copy()
        skipped = before - len(df)

        if skipped:
            print(f"    пропущено строк без координат: {skipped}", flush=True)

        df["layer"] = path.stem
        df["path"] = str(path)

        gdf = gpd.GeoDataFrame(
            df,
            geometry=gpd.points_from_xy(df[x_field], df[y_field]),
            crs=crs,
        )

        print(f"    добавлено точек: {len(gdf)}", flush=True)
        all_parts.append(gdf)

    tracks_gdf = pd.concat(all_parts, ignore_index=True)
    tracks_gdf = gpd.GeoDataFrame(tracks_gdf, geometry="geometry", crs=crs)

    print(f"Всего объединено точек: {len(tracks_gdf)}", flush=True)
    print(f"CRS табличных координат: {crs}", flush=True)
    print(f"Границы до перепроецирования: {tracks_gdf.total_bounds}", flush=True)

    if str(crs).upper() != str(target_crs).upper():
        print(f"Перепроецирую треки из {crs} в {target_crs}...", flush=True)
        tracks_gdf = tracks_gdf.to_crs(target_crs)
        print(f"Границы после перепроецирования: {tracks_gdf.total_bounds}", flush=True)

    return tracks_gdf


def autodetect_inputs(input_dir):
    tracks = find_input_file(
        input_dir,
        [
            "all.gpkg",
            "tracks.gpkg",
            "track.gpkg",
            "all.shp",
            "tracks.shp",
            "track.shp",
        ],
    )
    graph = find_input_file(input_dir, ["graph.gpkg", "graph.shp"])

    if graph is None:
        raise RuntimeError("Не найден файл графа. Положите в input файл graph.gpkg или graph.shp.")

    return tracks, graph


# ----------------------------
# Подготовка графа
# ----------------------------
def build_graph_data(graph_gdf):
    print("Готовлю граф...", flush=True)

    graph = graph_gdf.copy()
    graph = graph[graph.geometry.notna() & ~graph.geometry.is_empty].copy()
    graph = graph.reset_index(drop=True)

    print(f"  непустых сегментов графа: {len(graph)}", flush=True)

    has_id = "id" in graph.columns
    seg_ids = []
    seg_lens = {}

    for i, row in graph.iterrows():
        if i > 0 and i % 10000 == 0:
            print(f"  подготовлено сегментов графа: {i}/{len(graph)}", flush=True)

        seg_id = as_int(row["id"]) if has_id else int(i)
        if seg_id is None:
            seg_id = int(i)

        seg_ids.append(int(seg_id))
        seg_lens[int(seg_id)] = float(row.geometry.length)

    graph["__seg_id"] = seg_ids
    graph["__graph_idx"] = range(len(graph))

    print("  строю spatial index графа...", flush=True)
    _ = graph.sindex
    print("  spatial index готов", flush=True)

    return graph, seg_lens


# ----------------------------
# Быстрая привязка точек к графу
# ----------------------------
def snap_points_to_graph_fast(
    tracks_gdf,
    graph_work,
    tol_m,
    date_field,
    hour_field,
    min_field,
    sec_field,
    time_from_hour,
    time_to_hour,
):
    """
    Быстрый снап через geopandas.sjoin_nearest.
    Он заменяет медленный цикл, который проверял каждую точку отдельно.
    """
    print("  парсю дату и время точек...", flush=True)

    tracks_work = tracks_gdf.copy()
    tracks_work["__orig_idx"] = range(len(tracks_work))

    tracks_work["__dt"] = tracks_work.apply(
        lambda row: parse_datetime_from_fields(
            row,
            date_field,
            hour_field,
            min_field,
            sec_field,
        ),
        axis=1,
    )

    before = len(tracks_work)
    tracks_work = tracks_work[tracks_work["__dt"].notna()].copy()
    print(f"  точек с корректным временем: {len(tracks_work)}/{before}", flush=True)

    if time_from_hour is not None:
        tracks_work = tracks_work[tracks_work["__dt"].dt.hour >= int(time_from_hour)].copy()

    if time_to_hour is not None:
        tracks_work = tracks_work[tracks_work["__dt"].dt.hour < int(time_to_hour)].copy()

    print(f"  точек после фильтра по времени: {len(tracks_work)}", flush=True)

    if tracks_work.empty:
        return tracks_work

    graph_join = graph_work[["__seg_id", "__graph_idx", "geometry"]].copy()
    graph_join = graph_join.rename(
        columns={
            "__seg_id": "__snap_seg_id",
            "__graph_idx": "__snap_graph_idx",
        }
    )

    print("  выполняю быстрый nearest join точек к графу...", flush=True)
    print(f"  max_distance = {tol_m} м", flush=True)

    joined = gpd.sjoin_nearest(
        tracks_work,
        graph_join,
        how="inner",
        max_distance=float(tol_m),
        distance_col="dist_m",
    )

    if joined.empty:
        print("  не привязалась ни одна точка", flush=True)
        return joined

    # Если для одной точки нашлось несколько равноудаленных линий,
    # оставляем одну ближайшую запись.
    joined = joined.sort_values("dist_m").drop_duplicates("__orig_idx")

    print(f"  привязано точек: {len(joined)}/{len(tracks_work)}", flush=True)

    print("  считаю m_pos и snapped geometry...", flush=True)

    m_positions = []
    snapped_geoms = []
    total_joined = len(joined)

    for n, (_, row) in enumerate(joined.iterrows(), start=1):
        if n == 1 or n % 50000 == 0:
            print(f"    рассчитано m_pos: {n}/{total_joined}", flush=True)

        point = row.geometry
        line_idx = row["index_right"]
        line = graph_join.geometry.loc[line_idx]

        m_pos = float(line.project(point))
        snapped_pt = line.interpolate(m_pos)

        m_positions.append(m_pos)
        snapped_geoms.append(snapped_pt)

    joined["m_pos"] = m_positions
    joined["snapped_geometry"] = snapped_geoms

    print("  быстрый снап завершен", flush=True)
    return joined


# ----------------------------
# Выделение проходов по сегментам
# ----------------------------
def split_track_into_segment_runs(points, max_gap_s=300, min_points_per_run=2, min_run_dist_m=5.0):
    runs = []
    if not points:
        return runs

    cur = [points[0]]

    for i in range(1, len(points)):
        prev = points[i - 1]
        now = points[i]

        dt_gap = (now["dt"] - prev["dt"]).total_seconds()
        same_seg = prev["seg_id"] == now["seg_id"]

        if same_seg and 0 <= dt_gap <= float(max_gap_s):
            cur.append(now)
        else:
            runs.append(cur)
            cur = [now]

    if cur:
        runs.append(cur)

    filtered = []

    for run in runs:
        if len(run) < int(min_points_per_run):
            continue

        m0 = run[0]["m_pos"]
        m1 = run[-1]["m_pos"]

        if m0 is None or m1 is None:
            continue

        dist = abs(float(m1) - float(m0))
        if dist < float(min_run_dist_m):
            continue

        dt_s = (run[-1]["dt"] - run[0]["dt"]).total_seconds()
        if dt_s <= 0:
            continue

        filtered.append(run)

    return filtered


def build_passages_from_tracks(
    tracks,
    seglen_by_seg,
    max_gap_s=300,
    min_points_per_run=2,
    min_run_dist_m=5.0,
    min_speed_kmh=1.0,
    max_speed_kmh=180.0,
):
    passages = []
    total_tracks = len(tracks)

    for n, (tid, arr) in enumerate(tracks.items(), start=1):
        if n == 1 or n % 10 == 0:
            print(f"  обработка треков: {n}/{total_tracks}", flush=True)

        arr.sort(key=lambda x: x["dt"])
        runs = split_track_into_segment_runs(
            arr,
            max_gap_s=max_gap_s,
            min_points_per_run=min_points_per_run,
            min_run_dist_m=min_run_dist_m,
        )

        for run in runs:
            first = run[0]
            last = run[-1]

            seg_id = int(first["seg_id"])
            m_in = float(first["m_pos"])
            m_out = float(last["m_pos"])
            dt_s = float((last["dt"] - first["dt"]).total_seconds())

            if dt_s <= 0:
                continue

            dist_m = abs(m_out - m_in)
            if dist_m <= 0:
                continue

            speed_kmh = dist_m / dt_s * 3.6
            if speed_kmh < float(min_speed_kmh) or speed_kmh > float(max_speed_kmh):
                continue

            dir_sign = 1 if (m_out - m_in) >= 0 else -1
            dir_norm = "F" if dir_sign == 1 else "R"

            passages.append(
                {
                    "track_id": str(tid),
                    "seg_id": seg_id,
                    "hour_int": int(first["dt"].hour),
                    "entry_iso": first["dt"].strftime("%Y-%m-%d %H:%M:%S"),
                    "exit_iso": last["dt"].strftime("%Y-%m-%d %H:%M:%S"),
                    "dt_s": dt_s,
                    "m_in": m_in,
                    "m_out": m_out,
                    "dist_m": dist_m,
                    "seg_len_m": float(seglen_by_seg.get(seg_id, 0.0)),
                    "dir_sign": dir_sign,
                    "dir_norm": dir_norm,
                    "speed_kmh": speed_kmh,
                    "n_points": len(run),
                }
            )

    return passages


# ----------------------------
# Агрегация и запись результата
# ----------------------------
def make_stats(passages):
    agg = defaultdict(lambda: {"sum": 0.0, "cnt": 0, "min": None, "max": None})

    for p in passages:
        key = (int(p["seg_id"]), str(p["dir_norm"]), int(p["hour_int"]))
        a = agg[key]
        spd = float(p["speed_kmh"])

        a["sum"] += spd
        a["cnt"] += 1
        a["min"] = spd if a["min"] is None else min(a["min"], spd)
        a["max"] = spd if a["max"] is None else max(a["max"], spd)

    rows = []
    stats_map = {}

    for (seg, d, h), v in agg.items():
        mean = v["sum"] / v["cnt"] if v["cnt"] else None

        rows.append(
            {
                "seg_id": seg,
                "hour_int": h,
                "dir_norm": d,
                "speed_mean": mean,
                "speed_min": v["min"],
                "speed_max": v["max"],
                "count": v["cnt"],
            }
        )

        stats_map[(seg, d, h)] = {
            "mean": mean,
            "cnt": v["cnt"],
            "min": v["min"],
            "max": v["max"],
        }

    return pd.DataFrame(rows), stats_map


def make_graph_with_stats(graph_gdf, stats_map):
    out = graph_gdf.copy()
    has_id = "id" in out.columns

    print("  добавляю поля статистики в граф...", flush=True)

    new_cols = {}
    for d in ("F", "R"):
        for h in range(24):
            new_cols[f"{d}_mean_h{h:02d}"] = None
            new_cols[f"{d}_cnt_h{h:02d}"] = 0
            new_cols[f"{d}_min_h{h:02d}"] = None
            new_cols[f"{d}_max_h{h:02d}"] = None

    out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=graph_gdf.crs)

    total = len(out)

    for n, (idx, row) in enumerate(out.iterrows(), start=1):
        if n == 1 or n % 10000 == 0:
            print(f"  заполнено сегментов graph_with_stats: {n}/{total}", flush=True)

        seg_id = as_int(row["id"]) if has_id else int(idx)
        if seg_id is None:
            seg_id = int(idx)

        for d in ("F", "R"):
            for h in range(24):
                rec = stats_map.get((int(seg_id), d, h))
                if rec:
                    out.at[idx, f"{d}_mean_h{h:02d}"] = rec["mean"]
                    out.at[idx, f"{d}_cnt_h{h:02d}"] = rec["cnt"]
                    out.at[idx, f"{d}_min_h{h:02d}"] = rec["min"]
                    out.at[idx, f"{d}_max_h{h:02d}"] = rec["max"]

    return out


def write_outputs(out_gpkg, snapped_gdf, passages_df, stats_df, graph_stats_gdf):
    out_gpkg = Path(out_gpkg)
    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    remove_existing_gpkg(out_gpkg)

    print("  пишу слой snapped_points...", flush=True)
    snapped_gdf.to_file(out_gpkg, layer="snapped_points", driver="GPKG", engine="pyogrio")

    print("  готовлю таблицы без геометрии...", flush=True)
    passages_gdf = gpd.GeoDataFrame(passages_df, geometry=[None] * len(passages_df), crs=None)
    stats_gdf = gpd.GeoDataFrame(stats_df, geometry=[None] * len(stats_df), crs=None)

    print("  пишу таблицу segment_passages...", flush=True)
    passages_gdf.to_file(out_gpkg, layer="segment_passages", driver="GPKG", engine="pyogrio")

    print("  пишу таблицу seg_speed_stats...", flush=True)
    stats_gdf.to_file(out_gpkg, layer="seg_speed_stats", driver="GPKG", engine="pyogrio")

    print("  пишу слой graph_with_stats...", flush=True)
    graph_stats_gdf.to_file(out_gpkg, layer="graph_with_stats", driver="GPKG", engine="pyogrio")

    return out_gpkg


# ----------------------------
# Основной алгоритм
# ----------------------------
def run_pipeline(
    tracks_path,
    graph_path,
    out_gpkg,
    tracks_dir=None,
    tracks_layer=None,
    graph_layer=None,
    x_field="X",
    y_field="Y",
    tracks_crs="EPSG:4326",
    tol_m=50.0,
    date_field="Дата",
    hour_field="Часы",
    min_field="Минуты",
    sec_field="Секунды",
    one_track=False,
    track_id_mode="layer_path",
    track_id_field=None,
    time_from_hour=None,
    time_to_hour=None,
    max_gap_s=300,
    min_points_per_run=2,
    min_run_dist_m=5.0,
    min_speed_kmh=1.0,
    max_speed_kmh=180.0,
):
    print("=== ЧТЕНИЕ ВХОДНЫХ ДАННЫХ ===", flush=True)

    if tracks_dir is not None:
        tracks_gdf = read_tracks_from_tables_folder(
            tracks_dir=tracks_dir,
            x_field=x_field,
            y_field=y_field,
            crs=tracks_crs,
            target_crs="EPSG:3857",
        )
    else:
        if tracks_path is None:
            raise RuntimeError(
                "Не найден файл треков. Положите input/all.gpkg или запустите "
                "с параметром --tracks-dir \"треки\"."
            )
        tracks_gdf = read_vector(tracks_path, layer=tracks_layer)

    graph_gdf = read_vector(graph_path, layer=graph_layer)

    print("=== ПРОВЕРКА CRS И ГЕОМЕТРИИ ===", flush=True)
    ensure_epsg_3857(tracks_gdf, "tracks")
    ensure_epsg_3857(graph_gdf, "graph")

    if not is_point_geometry(tracks_gdf):
        raise RuntimeError("Треки должны быть точечным слоем.")

    if not is_line_geometry(graph_gdf):
        raise RuntimeError("Граф должен быть линейным слоем.")

    required = [date_field, hour_field, min_field, sec_field]
    for nm in required:
        if nm not in tracks_gdf.columns:
            raise RuntimeError(f"В треках нет обязательного поля '{nm}'.")

    f_names = list(tracks_gdf.columns)

    if one_track:
        def get_tid(_row):
            return "track_0"

    else:
        if track_id_field is not None:
            if track_id_field not in f_names:
                raise RuntimeError(f"В треках нет поля track_id_field='{track_id_field}'.")

            def get_tid(row):
                return str(row[track_id_field])

        elif "track_id" in f_names:
            def get_tid(row):
                return str(row["track_id"])

        elif "id_track" in f_names:
            def get_tid(row):
                return str(row["id_track"])

        elif track_id_mode == "layer_path" and "layer" in f_names and "path" in f_names:
            def get_tid(row):
                return f"{row['layer']}|{row['path']}"

        elif track_id_mode == "layer_only" and "layer" in f_names:
            def get_tid(row):
                return str(row["layer"])

        else:
            print(
                "ВНИМАНИЕ: не найдено поле track_id, id_track, layer/path. "
                "Все точки будут считаться одним треком track_0.",
                flush=True,
            )

            def get_tid(_row):
                return "track_0"

    graph_work, seglen_by_seg = build_graph_data(graph_gdf)

    copy_fields = [date_field, hour_field, min_field, sec_field]
    for nm in ("Положение", "X", "Y", "layer", "path", "№", "track_id", "id_track"):
        if nm in f_names and nm not in copy_fields:
            copy_fields.append(nm)

    if track_id_field is not None and track_id_field in f_names and track_id_field not in copy_fields:
        copy_fields.append(track_id_field)

    print("=== СНАП ТОЧЕК К ГРАФУ ===", flush=True)
    print(f"Всего точек во входных треках: {len(tracks_gdf)}", flush=True)

    joined = snap_points_to_graph_fast(
        tracks_gdf=tracks_gdf,
        graph_work=graph_work,
        tol_m=tol_m,
        date_field=date_field,
        hour_field=hour_field,
        min_field=min_field,
        sec_field=sec_field,
        time_from_hour=time_from_hour,
        time_to_hour=time_to_hour,
    )

    tracks = defaultdict(list)
    snapped_rows = []
    snapped_geoms = []

    total = len(tracks_gdf)
    ok = len(joined)

    if ok == 0:
        raise RuntimeError(
            "Ни одна точка не привязалась к графу. "
            "Проверьте CRS, координаты X/Y или увеличьте --tol-m."
        )

    print("  собираю треки после снапа...", flush=True)

    for n, (_, row) in enumerate(joined.iterrows(), start=1):
        if n == 1 or n % 50000 == 0:
            print(f"    собрано точек в треки: {n}/{len(joined)}", flush=True)

        dt = row["__dt"]
        h = int(dt.hour)
        tid = get_tid(row)

        rec = {
            "dt": dt,
            "tid": tid,
            "pt": row["snapped_geometry"],
            "seg_id": int(row["__snap_seg_id"]),
            "graph_idx": int(row["__snap_graph_idx"]),
            "dist": float(row["dist_m"]),
            "m_pos": float(row["m_pos"]),
        }

        tracks[tid].append(rec)

        out_row = {}
        for nm in copy_fields:
            out_row[nm] = row[nm]

        out_row["track_id"] = str(tid)
        out_row["dt_iso"] = dt.strftime("%Y-%m-%d %H:%M:%S")
        out_row["time_sec"] = h * 3600 + int(dt.minute) * 60 + int(dt.second)
        out_row["hour_int"] = h
        out_row["seg_id"] = int(row["__snap_seg_id"])
        out_row["dist_m"] = float(row["dist_m"])
        out_row["m_pos"] = float(row["m_pos"])

        snapped_rows.append(out_row)
        snapped_geoms.append(row["snapped_geometry"])

    snapped_gdf = gpd.GeoDataFrame(snapped_rows, geometry=snapped_geoms, crs=tracks_gdf.crs)

    print(f"[1] точек всего: {total}, привязано: {ok}, треков: {len(tracks)}", flush=True)
    print(f"[2] snapped_points записано: {len(snapped_gdf)}", flush=True)

    print("=== ПОСТРОЕНИЕ ПРОХОДОВ ПО СЕГМЕНТАМ ===", flush=True)
    passages = build_passages_from_tracks(
        tracks,
        seglen_by_seg=seglen_by_seg,
        max_gap_s=max_gap_s,
        min_points_per_run=min_points_per_run,
        min_run_dist_m=min_run_dist_m,
        min_speed_kmh=min_speed_kmh,
        max_speed_kmh=max_speed_kmh,
    )

    passages_df = pd.DataFrame(
        passages,
        columns=[
            "track_id",
            "seg_id",
            "hour_int",
            "entry_iso",
            "exit_iso",
            "dt_s",
            "m_in",
            "m_out",
            "dist_m",
            "seg_len_m",
            "dir_sign",
            "dir_norm",
            "speed_kmh",
            "n_points",
        ],
    )

    print(f"[3] segment_passages строк: {len(passages_df)}", flush=True)

    print("=== АГРЕГАЦИЯ СТАТИСТИКИ ===", flush=True)
    stats_df, stats_map = make_stats(passages)

    if stats_df.empty:
        stats_df = pd.DataFrame(
            columns=[
                "seg_id",
                "hour_int",
                "dir_norm",
                "speed_mean",
                "speed_min",
                "speed_max",
                "count",
            ]
        )

    print(f"[4] seg_speed_stats строк: {len(stats_df)}", flush=True)

    print("=== СОЗДАНИЕ GRAPH_WITH_STATS ===", flush=True)
    graph_stats_gdf = make_graph_with_stats(graph_gdf, stats_map)
    print("[5] graph_with_stats создан", flush=True)

    print("=== ЗАПИСЬ РЕЗУЛЬТАТА В GPKG ===", flush=True)
    out_path = write_outputs(out_gpkg, snapped_gdf, passages_df, stats_df, graph_stats_gdf)
    print(f"[6] output saved: {out_path}", flush=True)

    return out_path


# ----------------------------
# Аргументы командной строки
# ----------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Расчет скорости прохождения сегментов по трекам.")

    parser.add_argument("--input-dir", default="input", help="Папка с входными данными. По умолчанию: input")
    parser.add_argument("--output-dir", default="output", help="Папка для результата. По умолчанию: output")

    parser.add_argument("--tracks", default=None, help="Путь к готовому слою/файлу треков. Если не указан — поиск input/all.gpkg.")
    parser.add_argument("--graph", default=None, help="Путь к слою/файлу графа. Если не указан — поиск input/graph.gpkg.")
    parser.add_argument("--out", default=None, help="Путь к выходному GeoPackage.")

    parser.add_argument(
        "--tracks-dir",
        default=None,
        help="Папка с CSV/XLS/XLSX-файлами треков. Если указана, программа объединит их сама.",
    )
    parser.add_argument("--x-field", default="X", help="Поле с координатой X в CSV/XLSX.")
    parser.add_argument("--y-field", default="Y", help="Поле с координатой Y в CSV/XLSX.")
    parser.add_argument(
        "--tracks-crs",
        default="EPSG:4326",
        help="CRS координат X/Y в таблицах. Обычно EPSG:4326 для долготы/широты или EPSG:3857 для метров.",
    )

    parser.add_argument("--tracks-layer", default=None, help="Имя слоя внутри GeoPackage с треками, если нужно.")
    parser.add_argument("--graph-layer", default=None, help="Имя слоя внутри GeoPackage с графом, если нужно.")

    parser.add_argument("--tol-m", type=float, default=50.0, help="Максимальная дистанция снапа, м.")

    parser.add_argument("--date-field", default="Дата")
    parser.add_argument("--hour-field", default="Часы")
    parser.add_argument("--min-field", default="Минуты")
    parser.add_argument("--sec-field", default="Секунды")

    parser.add_argument("--one-track", action="store_true", help="Считать все точки одним треком.")

    parser.add_argument(
        "--track-id-mode",
        default="layer_path",
        choices=["layer_path", "layer_only", "one_track"],
        help="Как формировать track_id, если нет явного поля track_id.",
    )

    parser.add_argument(
        "--track-id-field",
        default=None,
        help="Поле, по которому различать треки. Например: track_id, id_track, name.",
    )

    parser.add_argument("--time-from-hour", type=int, default=None, help="Начальный час включительно, например 9.")
    parser.add_argument("--time-to-hour", type=int, default=None, help="Конечный час не включительно, например 10.")

    parser.add_argument("--max-gap-s", type=float, default=300)
    parser.add_argument("--min-points-per-run", type=int, default=2)
    parser.add_argument("--min-run-dist-m", type=float, default=5.0)
    parser.add_argument("--min-speed-kmh", type=float, default=1.0)
    parser.add_argument("--max-speed-kmh", type=float, default=180.0)

    return parser.parse_args()


def main():
    args = parse_args()

    print("Программа запущена", flush=True)
    print("Текущая папка:", os.getcwd(), flush=True)
    print("Папка input:", Path(args.input_dir).resolve(), flush=True)
    print("Папка output:", Path(args.output_dir).resolve(), flush=True)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    auto_tracks, auto_graph = autodetect_inputs(input_dir)

    if args.graph is not None:
        graph_path = Path(args.graph)
    else:
        graph_path = auto_graph

    if args.tracks_dir is not None:
        tracks_path = None
    else:
        if args.tracks is not None:
            tracks_path = Path(args.tracks)
        else:
            tracks_path = auto_tracks

    out_gpkg = Path(args.out) if args.out else output_dir / "result.gpkg"

    one_track = args.one_track or args.track_id_mode == "one_track"

    run_pipeline(
        tracks_path=tracks_path,
        graph_path=graph_path,
        out_gpkg=out_gpkg,
        tracks_dir=args.tracks_dir,
        tracks_layer=args.tracks_layer,
        graph_layer=args.graph_layer,
        x_field=args.x_field,
        y_field=args.y_field,
        tracks_crs=args.tracks_crs,
        tol_m=args.tol_m,
        date_field=args.date_field,
        hour_field=args.hour_field,
        min_field=args.min_field,
        sec_field=args.sec_field,
        one_track=one_track,
        track_id_mode=args.track_id_mode,
        track_id_field=args.track_id_field,
        time_from_hour=args.time_from_hour,
        time_to_hour=args.time_to_hour,
        max_gap_s=args.max_gap_s,
        min_points_per_run=args.min_points_per_run,
        min_run_dist_m=args.min_run_dist_m,
        min_speed_kmh=args.min_speed_kmh,
        max_speed_kmh=args.max_speed_kmh,
    )


if __name__ == "__main__":
    main()
