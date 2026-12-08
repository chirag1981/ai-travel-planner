import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests
from app.utils import haversine_distance, normalize_uppercase

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)
GEO_CACHE_FILE = CACHE_DIR / "geocoding_cache.json"
DIST_CACHE_FILE = CACHE_DIR / "distance_cache.json"


def _load_json_cache(filepath: Path) -> dict:
    if filepath.exists():
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_json_cache(filepath: Path, data: dict):
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"Failed to persist cache {filepath}: {e}")


_geo_disk_cache = _load_json_cache(GEO_CACHE_FILE)
_dist_disk_cache = _load_json_cache(DIST_CACHE_FILE)


def _nominatim_query(query: str) -> list:
    try:
        resp = requests.get(
            f"https://nominatim.openstreetmap.org/search?q={query}&format=json&limit=1",
            headers={"User-Agent": "flask-ai-travel-planner/1.0"},
            timeout=8,
        )
        if resp.status_code == 200:
            return resp.json()
        return []
    except Exception as e:
        logger.warning(f"Nominatim lookup failed for {query}: {e}")
        return []


def geocode_city(city: str) -> Optional[Tuple[float, float, str]]:
    if not city:
        return None
    city_normalized = normalize_uppercase(city)
    cache_key = city_normalized.lower()

    if cache_key in _geo_disk_cache:
        val = _geo_disk_cache[cache_key]
        return tuple(val) if val else None

    # Try query
    res = _nominatim_query(city_normalized)
    if not res:
        res = _nominatim_query(f"{city_normalized}, India")

    if res:
        result = (float(res[0]["lon"]), float(res[0]["lat"]), res[0].get("display_name", city_normalized))
        _geo_disk_cache[cache_key] = result
        _save_json_cache(GEO_CACHE_FILE, _geo_disk_cache)
        return result

    _geo_disk_cache[cache_key] = None
    _save_json_cache(GEO_CACHE_FILE, _geo_disk_cache)
    return None


def batch_geocode(cities: List[str]) -> Tuple[Dict[str, Tuple[float, float, str]], List[Tuple[str, Optional[str]]], Dict[str, str]]:
    geo_map = {}
    warnings = []
    resolved_names = {}

    clean_cities = [normalize_uppercase(c) for c in cities if c and c.strip()]
    if not clean_cities:
        return geo_map, warnings, resolved_names

    with ThreadPoolExecutor(max_workers=min(len(clean_cities), 8)) as executor:
        results = list(executor.map(geocode_city, clean_cities))

    for city, result in zip(clean_cities, results):
        if result:
            lon, lat, display_name = result
            geo_map[city] = (lon, lat, display_name)
            short = display_name.split(",")[0].strip().upper()
            if short.lower() != city.lower():
                warnings.append((city, short))
            resolved_names[city] = short
        else:
            warnings.append((city, None))
            resolved_names[city] = city

    return geo_map, warnings, resolved_names


def get_driving_distance(coord_a: str, coord_b: str) -> Optional[float]:
    cache_key = f"{coord_a};{coord_b}"
    if cache_key in _dist_disk_cache:
        return _dist_disk_cache[cache_key]

    try:
        url = f"https://router.project-osrm.org/route/v1/driving/{coord_a};{coord_b}?overview=false"
        resp = requests.get(url, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            if "routes" in data and len(data["routes"]) > 0:
                dist_km = round(data["routes"][0]["distance"] / 1000, 1)
                _dist_disk_cache[cache_key] = dist_km
                _save_json_cache(DIST_CACHE_FILE, _dist_disk_cache)
                return dist_km
    except Exception as e:
        logger.warning(f"OSRM distance failed for {coord_a}->{coord_b}: {e}")

    # Fallback to haversine with road curvature factor 1.3
    try:
        lon1, lat1 = map(float, coord_a.split(","))
        lon2, lat2 = map(float, coord_b.split(","))
        dist_km = round(haversine_distance(lat1, lon1, lat2, lon2) * 1.3, 1)
        _dist_disk_cache[cache_key] = dist_km
        _save_json_cache(DIST_CACHE_FILE, _dist_disk_cache)
        return dist_km
    except Exception:
        return None


def get_osrm_table_matrix(coord_list: List[str]) -> Dict[Tuple[str, str], float]:
    if len(coord_list) < 2:
        return {}

    pair_map = {}
    missing = False

    for ca in coord_list:
        for cb in coord_list:
            if ca == cb:
                pair_map[(ca, cb)] = 0.0
                continue
            ckey = f"{ca};{cb}"
            if ckey in _dist_disk_cache:
                pair_map[(ca, cb)] = _dist_disk_cache[ckey]
            else:
                missing = True

    if not missing:
        return pair_map

    try:
        url = f"https://router.project-osrm.org/table/v1/driving/{';'.join(coord_list)}?annotations=distance"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            distances = data.get("distances", [])
            for i, ca in enumerate(coord_list):
                for j, cb in enumerate(coord_list):
                    if i < len(distances) and j < len(distances[i]) and distances[i][j] is not None:
                        dist_km = round(distances[i][j] / 1000, 1)
                        pair_map[(ca, cb)] = dist_km
                        _dist_disk_cache[f"{ca};{cb}"] = dist_km
            _save_json_cache(DIST_CACHE_FILE, _dist_disk_cache)
            return pair_map
    except Exception as e:
        logger.warning(f"OSRM table matrix lookup error: {e}")

    # Fallback to Haversine
    for ca in coord_list:
        for cb in coord_list:
            if (ca, cb) not in pair_map:
                try:
                    lon1, lat1 = map(float, ca.split(","))
                    lon2, lat2 = map(float, cb.split(","))
                    dist_km = round(haversine_distance(lat1, lon1, lat2, lon2) * 1.3, 1)
                    pair_map[(ca, cb)] = dist_km
                    _dist_disk_cache[f"{ca};{cb}"] = dist_km
                except Exception:
                    pair_map[(ca, cb)] = 0.0
    _save_json_cache(DIST_CACHE_FILE, _dist_disk_cache)
    return pair_map


def get_distance_matrix(locations: List[str]) -> float:
    geo_map, _, _ = batch_geocode(locations)
    coords = [f"{lon},{lat}" for city, (lon, lat, _) in geo_map.items()]
    if len(coords) < 2:
        return float(150 * (len(locations) - 1)) if len(locations) > 1 else 0.0

    dist_map = get_osrm_table_matrix(coords)
    total_dist = 0.0
    for i in range(len(coords) - 1):
        total_dist += dist_map.get((coords[i], coords[i + 1]), 0.0)
    return round(total_dist, 1)


def lookup_driving_distance(city_a: str, city_b: str) -> str:
    city_a = normalize_uppercase(city_a)
    city_b = normalize_uppercase(city_b)
    geo_map, _, _ = batch_geocode([city_a, city_b])
    if city_a not in geo_map or city_b not in geo_map:
        return f"Could not locate one or both cities: {city_a}, {city_b}"
    ca = f"{geo_map[city_a][0]},{geo_map[city_a][1]}"
    cb = f"{geo_map[city_b][0]},{geo_map[city_b][1]}"
    d = get_driving_distance(ca, cb)
    if d is not None:
        time_h = d / 60
        if time_h < 1:
            return f"{d} km (~{int(time_h * 60)} min drive)"
        return f"{d} km (~{time_h:.1f} hr drive)"
    return f"Could not calculate distance between {city_a} and {city_b}"


def optimize_route(start_point: str, dest_list: List[str]) -> Tuple[List[str], List[Tuple[str, Optional[str]]]]:
    start_point = normalize_uppercase(start_point)
    clean_dest = [normalize_uppercase(d) for d in dest_list if d and d.strip()]
    if len(clean_dest) <= 1:
        return clean_dest, []

    all_cities = [start_point] + clean_dest
    geo_map, warnings, _ = batch_geocode(all_cities)
    coords = {}
    coord_list = []
    for city in all_cities:
        if city in geo_map:
            lon, lat, _ = geo_map[city]
            cstr = f"{lon},{lat}"
            coords[city] = cstr
            if cstr not in coord_list:
                coord_list.append(cstr)

    dist_matrix = get_osrm_table_matrix(coord_list)
    unvisited = list(clean_dest)
    ordered = []
    current = start_point

    while unvisited:
        best_city = None
        best_dist = float("inf")
        curr_coord = coords.get(current)
        for city in unvisited:
            city_coord = coords.get(city)
            if curr_coord and city_coord:
                d = dist_matrix.get((curr_coord, city_coord))
                if d is not None and d < best_dist:
                    best_dist = d
                    best_city = city
        if best_city is None:
            best_city = unvisited[0]
        ordered.append(best_city)
        unvisited.remove(best_city)
        current = best_city

    return ordered, warnings
