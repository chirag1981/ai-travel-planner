import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import requests
from app.services.geo_service import geocode_city
from app.utils import haversine_distance, normalize_uppercase

logger = logging.getLogger(__name__)

CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)
PLACES_CACHE_FILE = CACHE_DIR / "places_cache.json"

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
]
NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
WIKI_API_URL = "https://en.wikipedia.org/w/api.php"
WIKI_SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
USER_AGENT = "flask-ai-travel-planner/1.0"


def _load_places_cache() -> dict:
    if PLACES_CACHE_FILE.exists():
        try:
            with open(PLACES_CACHE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_places_cache(data: dict) -> None:
    try:
        with open(PLACES_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"Failed to persist places cache: {e}")


_places_disk_cache = _load_places_cache()


def _fetch_wikipedia_summary(title: str) -> str:
    """Fetch a concise 1-2 sentence summary from Wikipedia REST API."""
    clean = title.split(":", 1)[1] if ":" in title else title
    clean = clean.strip().replace(" ", "_")
    if not clean:
        return ""
    try:
        resp = requests.get(
            f"{WIKI_SUMMARY_URL}{quote(clean)}",
            headers={"User-Agent": USER_AGENT},
            timeout=5,
        )
        if resp.status_code == 200:
            extract = resp.json().get("extract", "").strip()
            if extract:
                sentences = extract.split(". ")
                short = ". ".join(sentences[:2]).strip()
                return short if short.endswith(".") else f"{short}."
    except Exception:
        pass
    return ""


def _estimate_meta_from_km(dist_km: float) -> Tuple[str, str]:
    dist_km = round(dist_km * 1.25, 1)
    if dist_km < 0.3:
        return "0.3 km from center", "5 min"
    drive_min = max(5, int(dist_km * 3))
    return f"{dist_km} km from center", f"{drive_min} min"


def _fetch_wikipedia_attractions(lat: float, lon: float, city: str) -> List[Dict[str, str]]:
    """Fast, reliable attraction discovery via Wikipedia Geosearch API (no key needed)."""
    try:
        resp = requests.get(
            WIKI_API_URL,
            params={
                "action": "query",
                "list": "geosearch",
                "gscoord": f"{lat}|{lon}",
                "gsradius": 10000,
                "gslimit": 20,
                "format": "json",
            },
            headers={"User-Agent": USER_AGENT},
            timeout=8,
        )
        if resp.status_code != 200:
            return []
        geo_items = resp.json().get("query", {}).get("geosearch", [])
    except Exception as e:
        logger.warning(f"Wikipedia geosearch failed for {city}: {e}")
        return []

    attractions: List[Dict[str, str]] = []
    city_lower = city.lower()
    for item in geo_items:
        title = (item.get("title") or "").strip()
        if not title or title.lower() == city_lower:
            continue
        # Skip administrative/meta articles
        if any(skip in title.lower() for skip in ("district", "constituency", "railway station", "airport", "university", "tehsil")):
            continue

        dist_km = float(item.get("dist", 1000)) / 1000.0
        dist_str, drive_str = _estimate_meta_from_km(dist_km)
        desc = _fetch_wikipedia_summary(title) if len(attractions) < 8 else ""
        if not desc:
            desc = f"Notable landmark and point of interest in {city}."

        attractions.append({
            "name": title,
            "distance": dist_str,
            "drive_time": drive_str,
            "explore_time": "1.5 hours",
            "description": desc,
            "lat": float(item["lat"]) if item.get("lat") is not None else None,
            "lon": float(item["lon"]) if item.get("lon") is not None else None,
        })
        if len(attractions) >= 10:
            break

    return attractions


def _nominatim_places_fallback(city: str, lat: float, lon: float, kind_query: str, description: str, limit: int = 4) -> List[Dict[str, str]]:
    """Fast Nominatim POI fallback when Overpass is congested or slow."""
    try:
        resp = requests.get(
            NOMINATIM_SEARCH_URL,
            params={"q": f"{kind_query} in {city}", "format": "json", "limit": limit},
            headers={"User-Agent": USER_AGENT},
            timeout=6,
        )
        if resp.status_code != 200:
            return []
        items = resp.json()
    except Exception:
        return []

    results: List[Dict[str, str]] = []
    seen = set()
    for item in items:
        display = item.get("display_name", "")
        name = (item.get("name") or display.split(",")[0]).strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        p_lat = float(item.get("lat", lat))
        p_lon = float(item.get("lon", lon))
        dist_str, drive_str = _estimate_meta_from_km(haversine_distance(lon, lat, p_lon, p_lat))
        results.append({
            "name": name,
            "distance": dist_str,
            "drive_time": drive_str,
            "explore_time": "1 hour",
            "description": description,
            "lat": p_lat,
            "lon": p_lon,
        })
    return results


def _fetch_overpass_dining_shopping(lat: float, lon: float, city: str) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Lightweight Overpass node query for local restaurants and shopping bazaars, with Nominatim fallback."""
    query = f"""
    [out:json][timeout:6];
    (
      node(around:4500,{lat},{lon})["amenity"~"^(restaurant|cafe|marketplace)$"]["name"];
      node(around:4500,{lat},{lon})["shop"~"^(mall|craft|gift|antiques|clothes)$"]["name"];
    );
    out body 60;
    """
    elements = []
    for url in OVERPASS_URLS:
        try:
            resp = requests.post(
                url,
                data={"data": query},
                headers={"User-Agent": USER_AGENT},
                timeout=6,
            )
            if resp.status_code == 200:
                elements = resp.json().get("elements", [])
                break
        except Exception as e:
            logger.warning(f"Overpass lookup failed ({url}) for {city}: {e}")

    dining: List[Dict[str, str]] = []
    shopping: List[Dict[str, str]] = []
    seen = set()

    for el in elements:
        tags = el.get("tags", {})
        name = (tags.get("name:en") or tags.get("name") or "").strip()
        if not name or name.lower() in seen:
            continue
        el_lat = el.get("lat")
        el_lon = el.get("lon")
        if el_lat is None or el_lon is None:
            continue

        seen.add(name.lower())
        dist_km = haversine_distance(lon, lat, float(el_lon), float(el_lat))
        dist_str, drive_str = _estimate_meta_from_km(dist_km)

        amenity = tags.get("amenity", "")
        if amenity in {"restaurant", "cafe"} and len(dining) < 8:
            cuisine = tags.get("cuisine", "").replace(";", ", ").replace("_", " ").strip()
            desc = (
                f"Popular {amenity} in {city} serving {cuisine} cuisine."
                if cuisine
                else f"Local {amenity} in {city} for regional dishes and refreshments."
            )
            dining.append({
                "name": name,
                "distance": dist_str,
                "drive_time": drive_str,
                "explore_time": "1 hour",
                "description": desc,
                "lat": float(el_lat),
                "lon": float(el_lon),
            })
        elif (amenity == "marketplace" or tags.get("shop")) and len(shopping) < 8:
            kind = (tags.get("shop") or "market").replace("_", " ")
            shopping.append({
                "name": name,
                "distance": dist_str,
                "drive_time": drive_str,
                "explore_time": "1 hour",
                "description": f"Local {kind} in {city} for handicrafts, textiles, and regional souvenirs.",
                "lat": float(el_lat),
                "lon": float(el_lon),
            })

    if not dining:
        dining = _nominatim_places_fallback(
            city, lat, lon, "restaurant", f"Local restaurant in {city} for regional dishes and dining."
        )
    if not shopping:
        shopping = _nominatim_places_fallback(
            city, lat, lon, "market", f"Local market/bazaar in {city} for handicrafts, textiles, and shopping."
        )

    return dining, shopping


def fetch_city_places(
    city: str,
    geo_coords: Optional[Tuple[float, float]] = None,
) -> Dict[str, List[Dict[str, str]]]:
    """
    Fetch real attractions, dining spots, and shopping areas for a city using
    Wikipedia Geosearch + OpenStreetMap Overpass (no API key required), with disk caching.
    """
    empty: Dict[str, List[Dict[str, str]]] = {"attractions": [], "dining": [], "shopping": []}
    if not city or not city.strip():
        return empty

    city_norm = normalize_uppercase(city)
    cache_key = city_norm.lower()
    if cache_key in _places_disk_cache:
        return _places_disk_cache[cache_key]

    if geo_coords is None:
        geo = geocode_city(city_norm)
        if not geo:
            return empty
        lon, lat, _ = geo
    else:
        lon, lat = geo_coords

    attractions = _fetch_wikipedia_attractions(lat, lon, city_norm)
    dining, shopping = _fetch_overpass_dining_shopping(lat, lon, city_norm)

    result = {
        "attractions": attractions,
        "dining": dining,
        "shopping": shopping,
    }

    if any(result.values()):
        _places_disk_cache[cache_key] = result
        _save_places_cache(_places_disk_cache)

    return result
