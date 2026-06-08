from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
import math
import re
from typing import Optional

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString
from shapely.ops import substring

# =====================================================================
# НАСТРОЙКИ
# =====================================================================

BASE = Path(r"C:\Users\Liza\Desktop\ProjectPY\ot")
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "output"

# Если оставить None, скрипт сам возьмёт первый .shp из указанной папки.
TRACKS_PATH: Optional[Path] = None
ROUTES_PATH: Optional[Path] = None
STOPS_PATH: Optional[Path] = None

TARGET_CRS = "EPSG:3395"
TRACKS_CRS = "EPSG:4326"

OUT_GPKG = OUT_DIR / "res.gpkg"
OUT_CSV_SUMMARY = OUT_DIR / "res.csv"

# По твоим данным speed похож на м/с:
# 1.11111 м/с = 4 км/ч
# 1.94444 м/с = 7 км/ч
# Если окажется, что speed уже в км/ч, поставь "kmh".
TRACK_SPEED_UNITS = "mps"  # "mps" или "kmh"

ROUTE_SEGMENT_LEN_M = 100.0

MAX_TRACK_TO_ROUTE_DIST_M = 120.0
STOP_RADIUS_M = 35.0
STOP_APPROACH_RADIUS_M = 120.0

STOP_SPEED_KMH = 1.5

ACCEL_THRESHOLD_MPS2 = 0.10
BRAKE_THRESHOLD_MPS2 = -0.10

MIN_DT_S = 1.0
MAX_DT_S = 180.0
MAX_ROUTE_MOVE_M = 1500.0
MIN_ROUTE_MOVE_M = 2.0

MIN_POINTS_PER_TRACK = 3

SAVE_PROCESSED_POINTS = True

VEHICLE_TO_TSYS = {
    "bus": "A",
    "автобус": "A",
    "tram": "T",
    "трамвай": "T",
    "trolleybus": "TB",
    "троллейбус": "TB",
    "minibus": "MT",
    "маршрутка": "MT",
}


# =====================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =====================================================================

def find_first_shp(folder: Path) -> Path:
    if not folder.exists():
        raise FileNotFoundError(f"Папка не найдена: {folder}")

    files = sorted(list(folder.glob("*.shp")) + list(folder.glob("*.SHP")))

    if not files:
        raise FileNotFoundError(f"В папке нет .shp файлов: {folder}")

    if len(files) > 1:
        print(f"В папке {folder} найдено несколько .shp, беру первый: {files[0].name}")

    return files[0]


def save_layer(gdf: gpd.GeoDataFrame, gpkg_path: Path, layer_name: str):
    if gdf is None or len(gdf) == 0:
        print(f"Слой {layer_name} пустой, пропускаю сохранение")
        return

    gdf.to_file(gpkg_path, layer=layer_name, driver="GPKG")
    print(f"Сохранён слой: {layer_name} ({len(gdf)} объектов)")


def clean_text(value):
    if pd.isna(value):
        return None

    text = str(value).strip()
    return text if text else None


def extract_number(value) -> Optional[int]:
    if pd.isna(value):
        return None

    text = str(value)
    match = re.search(r"\d+", text)

    if not match:
        return None

    return int(match.group())


def parse_date_series(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", dayfirst=True)


def find_col(cols, candidates) -> Optional[str]:
    lower_map = {str(c).lower(): c for c in cols}

    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]

    return None


def ensure_linestring(geom):
    if geom is None or geom.is_empty:
        return None

    if geom.geom_type == "LineString":
        return geom

    if geom.geom_type == "MultiLineString":
        parts = [part for part in geom.geoms if part.length > 0]

        if not parts:
            return None

        if len(parts) == 1:
            return parts[0]

        return max(parts, key=lambda g: g.length)

    return None


def safe_substring(line, start_m: float, end_m: float):
    if line is None or line.is_empty:
        return None

    start_m = max(0.0, min(float(start_m), line.length))
    end_m = max(0.0, min(float(end_m), line.length))

    if end_m <= start_m:
        return None

    try:
        geom = substring(line, start_m, end_m)

        if geom is not None and not geom.is_empty and geom.length > 0:
            return geom

    except Exception:
        pass

    try:
        return LineString([line.interpolate(start_m), line.interpolate(end_m)])
    except Exception:
        return None


def speed_to_mps_and_kmh(speed_raw: pd.Series) -> tuple[pd.Series, pd.Series]:
    s = pd.to_numeric(speed_raw, errors="coerce")

    if TRACK_SPEED_UNITS.lower() == "mps":
        speed_mps = s
        speed_kmh = s * 3.6

    elif TRACK_SPEED_UNITS.lower() == "kmh":
        speed_kmh = s
        speed_mps = s / 3.6

    else:
        raise ValueError("TRACK_SPEED_UNITS должен быть 'mps' или 'kmh'")

    return speed_mps, speed_kmh


# =====================================================================
# ЧТЕНИЕ ДАННЫХ
# =====================================================================

def load_tracks(path: Path) -> gpd.GeoDataFrame:
    print(f"Читаю треки ОТ: {path}")

    df = gpd.read_file(path)

    required = ["uuid", "vehicle_ty", "route", "lat", "lon", "speed"]
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise RuntimeError(f"В треках не хватает обязательных полей: {missing}")

    date_col = find_col(df.columns, ["signal_tim", "accept_tim"])

    if date_col is None:
        raise RuntimeError("В треках не найдено поле даты signal_tim или accept_tim")

    hour_col = find_col(df.columns, ["час", "hour", "h"])
    minute_col = find_col(df.columns, ["мин", "минут", "minute", "m"])
    second_col = find_col(df.columns, ["сек", "second", "s"])

    if hour_col is None or minute_col is None or second_col is None:
        raise RuntimeError(
            "В треках не найдены поля времени час/мин/сек. "
            "Без точного времени нельзя считать ускорение, торможение и стоянку."
        )

    df = df.copy()

    df["date_base"] = parse_date_series(df[date_col])
    df["hour_int"] = pd.to_numeric(df[hour_col], errors="coerce").fillna(0).astype(int)
    df["minute_int"] = pd.to_numeric(df[minute_col], errors="coerce").fillna(0).astype(int)
    df["second_int"] = pd.to_numeric(df[second_col], errors="coerce").fillna(0).astype(int)

    df["datetime"] = (
        df["date_base"].dt.normalize()
        + pd.to_timedelta(df["hour_int"], unit="h")
        + pd.to_timedelta(df["minute_int"], unit="m")
        + pd.to_timedelta(df["second_int"], unit="s")
    )

    df["track_date"] = df["datetime"].dt.date.astype(str)

    df["uuid"] = df["uuid"].astype(str)
    df["vehicle_ty"] = df["vehicle_ty"].astype(str).str.strip()
    df["route"] = df["route"].astype(str).str.strip()
    df["route_num"] = df["route"].apply(extract_number)

    df["direction"] = pd.to_numeric(df.get("direction", np.nan), errors="coerce")

    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")

    df = df[
        df["lat"].notna()
        & df["lon"].notna()
        & df["datetime"].notna()
        & df["route_num"].notna()
    ].copy()

    df["speed_mps"], df["speed_kmh"] = speed_to_mps_and_kmh(df["speed"])
    df["speed_mps"] = df["speed_mps"].fillna(0)
    df["speed_kmh"] = df["speed_kmh"].fillna(0)

    gdf = gpd.GeoDataFrame(
        df,
        geometry=[Point(xy) for xy in zip(df["lon"], df["lat"])],
        crs=TRACKS_CRS,
    ).to_crs(TARGET_CRS)

    gdf["point_id"] = np.arange(1, len(gdf) + 1)

    print(f"Точек треков после подготовки: {len(gdf)}")
    return gdf


def load_routes(path: Path) -> gpd.GeoDataFrame:
    print(f"Читаю маршруты ОТ: {path}")

    routes = gpd.read_file(path).to_crs(TARGET_CRS)
    routes = routes.copy()

    rename_map = {
        "TSYSCODE": "transport_system",
        "LINENAME": "line_name",
        "NAME": "route_name",
        "DIRECTIO~1": "direction_code",
        "HEADWAY": "headway_raw",
        "TRAVELTIME": "travel_time_raw",
        "LENGTH": "length_raw",
    }

    routes = routes.rename(columns={k: v for k, v in rename_map.items() if k in routes.columns})

    if "route_uid" not in routes.columns:
        routes["route_uid"] = np.arange(1, len(routes) + 1)

    if "transport_system" not in routes.columns:
        routes["transport_system"] = None

    if "line_name" not in routes.columns:
        routes["line_name"] = None

    if "route_name" not in routes.columns:
        routes["route_name"] = None

    if "direction_code" not in routes.columns:
        routes["direction_code"] = None

    routes["transport_system"] = routes["transport_system"].apply(clean_text)
    routes["line_name"] = routes["line_name"].apply(clean_text)
    routes["route_name"] = routes["route_name"].apply(clean_text)
    routes["direction_code"] = routes["direction_code"].apply(clean_text)

    route_num_from_line = routes["line_name"].apply(extract_number)
    route_num_from_name = routes["route_name"].apply(extract_number)

    routes["route_num"] = pd.to_numeric(route_num_from_line, errors="coerce")
    routes["route_num"] = routes["route_num"].fillna(
        pd.to_numeric(route_num_from_name, errors="coerce")
    )
    routes["route_num"] = routes["route_num"].astype("Int64")

    routes["geometry"] = routes.geometry.apply(ensure_linestring)
    routes = routes[routes.geometry.notna() & ~routes.geometry.is_empty].copy()
    routes = routes[routes.geometry.length > 0].copy()

    routes["route_length_geom_m"] = routes.geometry.length

    print(f"Маршрутов после подготовки: {len(routes)}")
    return routes


def load_stops(path: Path) -> gpd.GeoDataFrame:
    print(f"Читаю остановочные пункты: {path}")

    stops = gpd.read_file(path).to_crs(TARGET_CRS)
    stops = stops.copy()

    if "NO" in stops.columns and "stop_id" not in stops.columns:
        stops = stops.rename(columns={"NO": "stop_id"})

    if "stop_id" not in stops.columns:
        stops["stop_id"] = np.arange(1, len(stops) + 1)

    stops["stop_id"] = pd.to_numeric(stops["stop_id"], errors="coerce").astype("Int64")
    stops = stops[stops.geometry.notna() & ~stops.geometry.is_empty].copy()

    print(f"Остановок после подготовки: {len(stops)}")
    return stops[["stop_id", "geometry"]].copy()


# =====================================================================
# ПРИВЯЗКА ТРЕКОВ К МАРШРУТАМ
# =====================================================================

@dataclass
class RouteMatch:
    route_uid: Optional[int]
    route_dist_median: float
    route_dist_mean: float
    matched_points: int


def get_route_candidates(routes: gpd.GeoDataFrame, route_num, vehicle_ty: str) -> gpd.GeoDataFrame:
    cand = routes[routes["route_num"] == route_num].copy()

    if cand.empty:
        return cand

    tsys = VEHICLE_TO_TSYS.get(str(vehicle_ty).strip().lower())

    if tsys:
        cand_t = cand[cand["transport_system"].astype(str).str.upper() == tsys.upper()].copy()

        if not cand_t.empty:
            cand = cand_t

    return cand


def choose_best_route_for_group(group: gpd.GeoDataFrame, routes: gpd.GeoDataFrame) -> RouteMatch:
    route_num = group["route_num"].iloc[0]
    vehicle_ty = group["vehicle_ty"].iloc[0]

    candidates = get_route_candidates(routes, route_num, vehicle_ty)

    if candidates.empty:
        return RouteMatch(None, math.inf, math.inf, 0)

    sample = group

    if len(sample) > 250:
        sample = sample.iloc[np.linspace(0, len(sample) - 1, 250).astype(int)]

    best = RouteMatch(None, math.inf, math.inf, 0)

    for _, route in candidates.iterrows():
        geom = route.geometry
        dists = sample.geometry.distance(geom)

        matched = int((dists <= MAX_TRACK_TO_ROUTE_DIST_M).sum())
        median = float(dists.median()) if len(dists) else math.inf
        mean = float(dists.mean()) if len(dists) else math.inf

        if best.route_uid is None:
            best = RouteMatch(int(route["route_uid"]), median, mean, matched)
        else:
            if (matched > best.matched_points) or (
                matched == best.matched_points and median < best.route_dist_median
            ):
                best = RouteMatch(int(route["route_uid"]), median, mean, matched)

    if best.route_dist_median > MAX_TRACK_TO_ROUTE_DIST_M:
        return RouteMatch(None, best.route_dist_median, best.route_dist_mean, best.matched_points)

    return best


def attach_tracks_to_routes(tracks: gpd.GeoDataFrame, routes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("Привязываю группы треков к маршрутам...")

    tracks = tracks.sort_values(["track_date", "vehicle_ty", "route", "uuid", "datetime"]).copy()

    route_by_uid = routes.set_index("route_uid")
    out_parts = []
    summary_records = []

    group_cols = ["track_date", "vehicle_ty", "route", "uuid"]
    total_groups = tracks.groupby(group_cols, dropna=False).ngroups

    for i, (key, group) in enumerate(tracks.groupby(group_cols, dropna=False), start=1):
        group = group.sort_values("datetime").copy()

        if len(group) < MIN_POINTS_PER_TRACK:
            continue

        match = choose_best_route_for_group(group, routes)

        if match.route_uid is None:
            summary_records.append({
                "track_date": key[0],
                "vehicle_ty": key[1],
                "route": key[2],
                "uuid": key[3],
                "points": len(group),
                "route_uid": pd.NA,
                "route_match_status": "not_matched",
                "route_dist_median": match.route_dist_median,
                "route_dist_mean": match.route_dist_mean,
                "matched_points_sample": match.matched_points,
            })
            continue

        route_row = route_by_uid.loc[match.route_uid]
        route_geom = route_row.geometry

        group["route_uid"] = int(match.route_uid)
        group["route_line_name"] = route_row.get("line_name", None)
        group["direction_code"] = route_row.get("direction_code", None)
        group["dist_to_route_m"] = group.geometry.distance(route_geom)
        group["route_m"] = group.geometry.apply(route_geom.project)

        group = group[group["dist_to_route_m"] <= MAX_TRACK_TO_ROUTE_DIST_M].copy()

        if len(group) >= MIN_POINTS_PER_TRACK:
            out_parts.append(group)

        summary_records.append({
            "track_date": key[0],
            "vehicle_ty": key[1],
            "route": key[2],
            "uuid": key[3],
            "points": len(group),
            "route_uid": int(match.route_uid),
            "route_match_status": "matched",
            "route_dist_median": match.route_dist_median,
            "route_dist_mean": match.route_dist_mean,
            "matched_points_sample": match.matched_points,
        })

        if i % 100 == 0 or i == total_groups:
            print(f"  обработано групп: {i}/{total_groups}")

    summary = pd.DataFrame(summary_records)
    summary.to_csv(OUT_DIR / "res_2.csv", index=False, encoding="utf-8-sig")

    if not out_parts:
        raise RuntimeError(
            "Не удалось привязать треки ни к одному маршруту. "
            "Проверь CRS, номера маршрутов и MAX_TRACK_TO_ROUTE_DIST_M."
        )

    out = pd.concat(out_parts, ignore_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=TARGET_CRS)

    print(f"Точек после привязки к маршрутам: {len(out)}")
    return out


def attach_nearest_stops(points: gpd.GeoDataFrame, stops: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("Ищу ближайшие остановки для точек треков...")

    src = points.copy()
    src["_pt_key"] = np.arange(len(src))

    nearest = gpd.sjoin_nearest(
        src,
        stops[["stop_id", "geometry"]],
        how="left",
        max_distance=STOP_APPROACH_RADIUS_M,
        distance_col="dist_to_stop_m",
        lsuffix="track",
        rsuffix="stop",
    )

    nearest = gpd.GeoDataFrame(nearest, geometry="geometry", crs=TARGET_CRS)

    nearest = (
        nearest.sort_values(["_pt_key", "dist_to_stop_m"], na_position="last")
        .drop_duplicates("_pt_key", keep="first")
        .drop(columns=["_pt_key"])
        .copy()
    )

    return nearest


# =====================================================================
# РАСЧЁТ ДИНАМИКИ
# =====================================================================

def compute_point_dynamics(points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("Считаю динамику точек: dt, ускорение, стоянки...")

    points = points.sort_values(["track_date", "vehicle_ty", "route", "uuid", "datetime"]).copy()

    group_cols = ["track_date", "vehicle_ty", "route", "uuid", "route_uid"]
    parts = []

    for _, group in points.groupby(group_cols, dropna=False):
        group = group.sort_values("datetime").copy()

        group["prev_datetime"] = group["datetime"].shift(1)
        group["dt_s"] = (group["datetime"] - group["prev_datetime"]).dt.total_seconds()

        group["prev_speed_mps"] = group["speed_mps"].shift(1)
        group["accel_mps2"] = (group["speed_mps"] - group["prev_speed_mps"]) / group["dt_s"]

        group.loc[(group["dt_s"] <= 0) | (group["dt_s"] > MAX_DT_S), "accel_mps2"] = np.nan

        group["is_near_stop"] = (
            group["dist_to_stop_m"].notna()
            & (group["dist_to_stop_m"] <= STOP_APPROACH_RADIUS_M)
        )

        group["is_at_stop"] = (
            group["dist_to_stop_m"].notna()
            & (group["dist_to_stop_m"] <= STOP_RADIUS_M)
        )

        group["is_stopped"] = group["is_at_stop"] & (group["speed_kmh"] <= STOP_SPEED_KMH)
        group["is_braking"] = group["is_near_stop"] & (group["accel_mps2"] <= BRAKE_THRESHOLD_MPS2)
        group["is_accelerating"] = group["is_near_stop"] & (group["accel_mps2"] >= ACCEL_THRESHOLD_MPS2)

        group["phase"] = "moving"
        group.loc[group["is_braking"], "phase"] = "braking"
        group.loc[group["is_accelerating"], "phase"] = "accelerating"
        group.loc[group["is_stopped"], "phase"] = "stopped"

        parts.append(group)

    out = pd.concat(parts, ignore_index=True)
    return gpd.GeoDataFrame(out, geometry="geometry", crs=TARGET_CRS)


def build_interval_records(points: gpd.GeoDataFrame) -> pd.DataFrame:
    print("Формирую интервалы между соседними точками...")

    records = []
    group_cols = ["track_date", "vehicle_ty", "route", "uuid", "route_uid"]

    for _, group in points.groupby(group_cols, dropna=False):
        group = group.sort_values("datetime").reset_index(drop=True)

        if len(group) < 2:
            continue

        for i in range(1, len(group)):
            a = group.iloc[i - 1]
            b = group.iloc[i]

            dt_s = (b["datetime"] - a["datetime"]).total_seconds()

            if pd.isna(dt_s) or dt_s < MIN_DT_S or dt_s > MAX_DT_S:
                continue

            ds_m = abs(float(b["route_m"]) - float(a["route_m"]))

            if ds_m > MAX_ROUTE_MOVE_M:
                continue

            center_m = (float(a["route_m"]) + float(b["route_m"])) / 2.0
            seg_idx = int(center_m // ROUTE_SEGMENT_LEN_M)
            hour = int(a["datetime"].hour)

            a_stopped = bool(a.get("is_stopped", False))
            b_stopped = bool(b.get("is_stopped", False))

            interval_stopped = a_stopped and b_stopped and ds_m <= MIN_ROUTE_MOVE_M

            is_braking = bool(a.get("is_braking", False)) or bool(b.get("is_braking", False))
            is_accelerating = bool(a.get("is_accelerating", False)) or bool(b.get("is_accelerating", False))

            stop_id = pd.NA
            dist_a = a.get("dist_to_stop_m", np.nan)
            dist_b = b.get("dist_to_stop_m", np.nan)

            if pd.notna(dist_a) or pd.notna(dist_b):
                if pd.isna(dist_b) or (pd.notna(dist_a) and dist_a <= dist_b):
                    stop_id = a.get("stop_id", pd.NA)
                else:
                    stop_id = b.get("stop_id", pd.NA)

            records.append({
                "track_date": a["track_date"],
                "vehicle_ty": a["vehicle_ty"],
                "route": a["route"],
                "uuid": a["uuid"],
                "route_uid": int(a["route_uid"]),
                "direction_code": a.get("direction_code", None),
                "hour": hour,
                "seg_idx": seg_idx,
                "datetime_from": a["datetime"],
                "datetime_to": b["datetime"],
                "dt_s": float(dt_s),
                "ds_m": float(ds_m),
                "speed_from_kmh": float(a["speed_kmh"]),
                "speed_to_kmh": float(b["speed_kmh"]),
                "speed_mean_points_kmh": float(np.nanmean([a["speed_kmh"], b["speed_kmh"]])),
                "accel_mps2": b.get("accel_mps2", np.nan),
                "is_stopped_interval": interval_stopped,
                "is_braking_interval": is_braking,
                "is_accelerating_interval": is_accelerating,
                "near_stop_id": stop_id,
            })

    return pd.DataFrame(records)


# =====================================================================
# ЛИНЕЙНЫЕ АГРЕГАТЫ ПО МАРШРУТУ
# =====================================================================

def aggregate_route_segments(intervals: pd.DataFrame, routes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("Считаю агрегаты скорости по линейным сегментам маршрутов...")

    if intervals.empty:
        return gpd.GeoDataFrame(columns=[], geometry="geometry", crs=TARGET_CRS)

    df = intervals.copy()

    df["moving_dt_s"] = np.where(df["is_stopped_interval"], 0.0, df["dt_s"])
    df["moving_ds_m"] = np.where(df["is_stopped_interval"], 0.0, df["ds_m"])

    df["stop_time_s"] = np.where(df["is_stopped_interval"], df["dt_s"], 0.0)
    df["braking_time_s"] = np.where(df["is_braking_interval"], df["dt_s"], 0.0)
    df["acceleration_time_s"] = np.where(df["is_accelerating_interval"], df["dt_s"], 0.0)

    df["braking_accel"] = np.where(df["is_braking_interval"], df["accel_mps2"], np.nan)
    df["positive_accel"] = np.where(df["is_accelerating_interval"], df["accel_mps2"], np.nan)

    group_cols = ["route_uid", "route", "vehicle_ty", "direction_code", "hour", "seg_idx"]

    agg = (
        df.groupby(group_cols, dropna=False)
        .agg(
            interval_count=("dt_s", "count"),
            vehicle_count=("uuid", "nunique"),
            total_time_s=("dt_s", "sum"),
            moving_time_s=("moving_dt_s", "sum"),
            total_dist_m=("ds_m", "sum"),
            moving_dist_m=("moving_ds_m", "sum"),
            stop_time_s=("stop_time_s", "sum"),
            braking_time_s=("braking_time_s", "sum"),
            acceleration_time_s=("acceleration_time_s", "sum"),
            speed_point_mean_kmh=("speed_mean_points_kmh", "mean"),
            speed_point_min_kmh=("speed_mean_points_kmh", "min"),
            speed_point_max_kmh=("speed_mean_points_kmh", "max"),
            avg_braking_accel_mps2=("braking_accel", "mean"),
            avg_accel_mps2=("positive_accel", "mean"),
        )
        .reset_index()
    )

    agg["speed_with_stops_kmh"] = np.where(
        agg["total_time_s"] > 0,
        agg["total_dist_m"] / agg["total_time_s"] * 3.6,
        np.nan,
    )

    agg["speed_moving_kmh"] = np.where(
        agg["moving_time_s"] > 0,
        agg["moving_dist_m"] / agg["moving_time_s"] * 3.6,
        np.nan,
    )

    agg["calc_method"] = "intervals"

    return make_route_segment_geometries(agg, routes)


def aggregate_route_segments_from_points(points: gpd.GeoDataFrame, routes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("Интервалы не дали результата. Считаю линейные агрегаты по точкам треков...")

    if points is None or len(points) == 0:
        return gpd.GeoDataFrame(columns=[], geometry="geometry", crs=TARGET_CRS)

    df = points.copy()
    df = df[df["route_uid"].notna() & df["route_m"].notna()].copy()

    if df.empty:
        return gpd.GeoDataFrame(columns=[], geometry="geometry", crs=TARGET_CRS)

    df["seg_idx"] = (pd.to_numeric(df["route_m"], errors="coerce") // ROUTE_SEGMENT_LEN_M).astype("Int64")
    df = df[df["seg_idx"].notna()].copy()

    df["hour"] = pd.to_datetime(df["datetime"], errors="coerce").dt.hour
    df = df[df["hour"].notna()].copy()
    df["hour"] = df["hour"].astype(int)

    df["speed_kmh"] = pd.to_numeric(df["speed_kmh"], errors="coerce")
    df["accel_mps2"] = pd.to_numeric(df.get("accel_mps2", np.nan), errors="coerce")

    is_stopped = df.get("is_stopped", False)

    if not isinstance(is_stopped, pd.Series):
        is_stopped = pd.Series(False, index=df.index)

    df["moving_speed_kmh"] = df["speed_kmh"].where(
        (~is_stopped.astype(bool)) & (df["speed_kmh"] > STOP_SPEED_KMH)
    )

    is_braking = df.get("is_braking", False)

    if not isinstance(is_braking, pd.Series):
        is_braking = pd.Series(False, index=df.index)

    is_accelerating = df.get("is_accelerating", False)

    if not isinstance(is_accelerating, pd.Series):
        is_accelerating = pd.Series(False, index=df.index)

    df["braking_accel"] = df["accel_mps2"].where(is_braking.astype(bool))
    df["positive_accel"] = df["accel_mps2"].where(is_accelerating.astype(bool))

    group_cols = ["route_uid", "route", "vehicle_ty", "direction_code", "hour", "seg_idx"]

    agg = (
        df.groupby(group_cols, dropna=False)
        .agg(
            point_count=("speed_kmh", "count"),
            vehicle_count=("uuid", "nunique"),
            speed_with_stops_kmh=("speed_kmh", "mean"),
            speed_moving_kmh=("moving_speed_kmh", "mean"),
            speed_point_mean_kmh=("speed_kmh", "mean"),
            speed_point_min_kmh=("speed_kmh", "min"),
            speed_point_max_kmh=("speed_kmh", "max"),
            avg_braking_accel_mps2=("braking_accel", "mean"),
            avg_accel_mps2=("positive_accel", "mean"),
        )
        .reset_index()
    )

    agg["calc_method"] = "points"

    agg["interval_count"] = pd.NA
    agg["total_time_s"] = np.nan
    agg["moving_time_s"] = np.nan
    agg["stop_time_s"] = np.nan
    agg["braking_time_s"] = np.nan
    agg["acceleration_time_s"] = np.nan
    agg["total_dist_m"] = np.nan
    agg["moving_dist_m"] = np.nan

    return make_route_segment_geometries(agg, routes)


def make_route_segment_geometries(agg: pd.DataFrame, routes: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    route_geom_map = routes.set_index("route_uid")["geometry"].to_dict()

    geoms = []
    from_m_list = []
    to_m_list = []

    for _, row in agg.iterrows():
        route_geom = route_geom_map.get(row["route_uid"])

        from_m = float(row["seg_idx"]) * ROUTE_SEGMENT_LEN_M
        to_m = from_m + ROUTE_SEGMENT_LEN_M

        if route_geom is not None:
            to_m = min(to_m, route_geom.length)

        geom = safe_substring(route_geom, from_m, to_m)

        geoms.append(geom)
        from_m_list.append(from_m)
        to_m_list.append(to_m)

    agg = agg.copy()
    agg["seg_from_m"] = from_m_list
    agg["seg_to_m"] = to_m_list

    out = gpd.GeoDataFrame(agg, geometry=geoms, crs=TARGET_CRS)
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()

    if out.empty:
        return out

    out["segment_id"] = out["route_uid"].astype(str) + "_" + out["seg_idx"].astype(str)

    preferred_cols = [
        "segment_id",
        "route",
        "vehicle_ty",
        "route_uid",
        "direction_code",
        "hour",
        "seg_idx",
        "seg_from_m",
        "seg_to_m",
        "calc_method",
        "speed_with_stops_kmh",
        "speed_moving_kmh",
        "speed_point_mean_kmh",
        "speed_point_min_kmh",
        "speed_point_max_kmh",
        "point_count",
        "interval_count",
        "vehicle_count",
        "total_time_s",
        "moving_time_s",
        "stop_time_s",
        "braking_time_s",
        "acceleration_time_s",
        "avg_braking_accel_mps2",
        "avg_accel_mps2",
        "total_dist_m",
        "moving_dist_m",
        "geometry",
    ]

    for col in preferred_cols:
        if col not in out.columns and col != "geometry":
            out[col] = pd.NA

    return out[preferred_cols].copy()


# =====================================================================
# ОСТАНОВКИ И АГРЕГАТЫ ПО ОСТАНОВКАМ
# =====================================================================

def build_stop_events(points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    print("Формирую события стоянки на остановках...")

    records = []
    event_id = 1

    group_cols = ["track_date", "vehicle_ty", "route", "uuid", "route_uid"]

    for _, group in points.groupby(group_cols, dropna=False):
        group = group.sort_values("datetime").reset_index(drop=True).copy()

        stopped = group[group["is_stopped"] & group["stop_id"].notna()].copy()

        if stopped.empty:
            continue

        stopped["prev_time"] = stopped["datetime"].shift(1)
        stopped["prev_stop"] = stopped["stop_id"].shift(1)
        stopped["gap_s"] = (stopped["datetime"] - stopped["prev_time"]).dt.total_seconds()

        stopped["new_event"] = (
            stopped["prev_time"].isna()
            | (stopped["stop_id"] != stopped["prev_stop"])
            | (stopped["gap_s"] > MAX_DT_S)
        )

        stopped["event_local"] = stopped["new_event"].cumsum()

        for _, ev in stopped.groupby("event_local"):
            ev = ev.sort_values("datetime")

            start = ev["datetime"].min()
            end = ev["datetime"].max()
            duration = (end - start).total_seconds()

            stop_id = ev["stop_id"].iloc[0]
            route_m = float(ev["route_m"].median())

            try:
                geom = ev.geometry.union_all().centroid
            except Exception:
                geom = ev.geometry.unary_union.centroid

            records.append({
                "event_id": event_id,
                "track_date": ev["track_date"].iloc[0],
                "vehicle_ty": ev["vehicle_ty"].iloc[0],
                "route": ev["route"].iloc[0],
                "uuid": ev["uuid"].iloc[0],
                "route_uid": int(ev["route_uid"].iloc[0]),
                "direction_code": ev["direction_code"].iloc[0],
                "stop_id": int(stop_id),
                "hour": int(start.hour),
                "stop_start_time": start,
                "stop_end_time": end,
                "stop_duration_s": float(duration),
                "points_count": len(ev),
                "route_m": route_m,
                "min_speed_kmh": float(ev["speed_kmh"].min()),
                "max_speed_kmh": float(ev["speed_kmh"].max()),
                "geometry": geom,
            })

            event_id += 1

    if not records:
        return gpd.GeoDataFrame(columns=[], geometry="geometry", crs=TARGET_CRS)

    return gpd.GeoDataFrame(records, geometry="geometry", crs=TARGET_CRS)


def aggregate_stops(
    stop_events: gpd.GeoDataFrame,
    intervals: pd.DataFrame,
    stops: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    print("Считаю агрегаты по остановкам...")

    event_agg = pd.DataFrame()

    if stop_events is not None and len(stop_events) > 0:
        event_agg = (
            pd.DataFrame(stop_events.drop(columns="geometry"))
            .groupby(["stop_id", "route", "vehicle_ty", "hour"], dropna=False)
            .agg(
                stop_events_count=("event_id", "count"),
                avg_stop_duration_s=("stop_duration_s", "mean"),
                min_stop_duration_s=("stop_duration_s", "min"),
                max_stop_duration_s=("stop_duration_s", "max"),
                vehicles_count=("uuid", "nunique"),
            )
            .reset_index()
        )

    interval_agg = pd.DataFrame()

    if intervals is not None and not intervals.empty:
        near = intervals[intervals["near_stop_id"].notna()].copy()

        if not near.empty:
            near["braking_time_s"] = np.where(near["is_braking_interval"], near["dt_s"], 0.0)
            near["acceleration_time_s"] = np.where(near["is_accelerating_interval"], near["dt_s"], 0.0)

            near["braking_accel"] = np.where(near["is_braking_interval"], near["accel_mps2"], np.nan)
            near["positive_accel"] = np.where(near["is_accelerating_interval"], near["accel_mps2"], np.nan)

            near = near.rename(columns={"near_stop_id": "stop_id"})
            near["stop_id"] = pd.to_numeric(near["stop_id"], errors="coerce").astype("Int64")

            interval_agg = (
                near.groupby(["stop_id", "route", "vehicle_ty", "hour"], dropna=False)
                .agg(
                    interval_count_near_stop=("dt_s", "count"),
                    total_time_near_stop_s=("dt_s", "sum"),
                    braking_time_s=("braking_time_s", "sum"),
                    acceleration_time_s=("acceleration_time_s", "sum"),
                    avg_braking_accel_mps2=("braking_accel", "mean"),
                    avg_accel_mps2=("positive_accel", "mean"),
                    avg_speed_near_stop_kmh=("speed_mean_points_kmh", "mean"),
                )
                .reset_index()
            )

    if event_agg.empty and interval_agg.empty:
        return gpd.GeoDataFrame(columns=[], geometry="geometry", crs=TARGET_CRS)

    if event_agg.empty:
        out = interval_agg

    elif interval_agg.empty:
        out = event_agg

    else:
        out = event_agg.merge(
            interval_agg,
            on=["stop_id", "route", "vehicle_ty", "hour"],
            how="outer",
        )

    out["stop_id"] = pd.to_numeric(out["stop_id"], errors="coerce").astype("Int64")

    stop_geom = stops[["stop_id", "geometry"]].copy()
    out = out.merge(stop_geom, on="stop_id", how="left")

    out = gpd.GeoDataFrame(out, geometry="geometry", crs=TARGET_CRS)
    out = out[out.geometry.notna() & ~out.geometry.is_empty].copy()

    return out


# =====================================================================
# MAIN
# =====================================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tracks_path = TRACKS_PATH or find_first_shp(DATA_DIR / "9_Треки ОТ")
    routes_path = ROUTES_PATH or find_first_shp(DATA_DIR / "7_Маршруты ОТ")
    stops_path = STOPS_PATH or find_first_shp(DATA_DIR / "4_Остановочные пункты")

    if OUT_GPKG.exists():
        OUT_GPKG.unlink()

    tracks = load_tracks(tracks_path)
    routes = load_routes(routes_path)
    stops = load_stops(stops_path)

    print("\n=== ПРИВЯЗКА И РАСЧЁТ ===")

    tracks_routed = attach_tracks_to_routes(tracks, routes)
    tracks_stops = attach_nearest_stops(tracks_routed, stops)

    points = compute_point_dynamics(tracks_stops)
    intervals = build_interval_records(points)

    route_segments = aggregate_route_segments(intervals, routes)

    if route_segments is None or len(route_segments) == 0:
        route_segments = aggregate_route_segments_from_points(points, routes)

    stop_events = build_stop_events(points)
    stop_aggregates = aggregate_stops(stop_events, intervals, stops)

    print("\n=== СОХРАНЕНИЕ ===")

    save_layer(route_segments, OUT_GPKG, "route_speed_segments")
    save_layer(stop_events, OUT_GPKG, "stop_events")
    save_layer(stop_aggregates, OUT_GPKG, "stop_aggregates")

    if SAVE_PROCESSED_POINTS:
        keep_cols = [
            "point_id",
            "track_date",
            "datetime",
            "uuid",
            "vehicle_ty",
            "route",
            "route_uid",
            "route_line_name",
            "direction_code",
            "lat",
            "lon",
            "speed_mps",
            "speed_kmh",
            "direction",
            "route_m",
            "dist_to_route_m",
            "stop_id",
            "dist_to_stop_m",
            "dt_s",
            "accel_mps2",
            "is_stopped",
            "is_braking",
            "is_accelerating",
            "phase",
            "geometry",
        ]

        keep_cols = [c for c in keep_cols if c in points.columns]
        save_layer(points[keep_cols].copy(), OUT_GPKG, "processed_track_points")

    summary = pd.DataFrame({
        "metric": [
            "tracks_input_points",
            "tracks_routed_points",
            "intervals",
            "route_speed_segments",
            "stop_events",
            "stop_aggregates",
            "routes_total",
            "stops_total",
            "speed_units",
            "route_segment_len_m",
        ],
        "value": [
            len(tracks),
            len(points),
            len(intervals),
            len(route_segments),
            len(stop_events),
            len(stop_aggregates),
            len(routes),
            len(stops),
            TRACK_SPEED_UNITS,
            ROUTE_SEGMENT_LEN_M,
        ],
    })

    summary.to_csv(OUT_CSV_SUMMARY, index=False, encoding="utf-8-sig")

    print("\n=== СВОДКА ===")
    print(summary.to_string(index=False))

    print(f"\nGeoPackage: {OUT_GPKG}")
    print(f"CSV summary: {OUT_CSV_SUMMARY}")
    print("Дополнительно сохранён CSV привязки маршрутов: ot_route_match_summary.csv")


if __name__ == "__main__":
    main()