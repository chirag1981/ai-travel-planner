import streamlit as st
import requests
import os
from dotenv import load_dotenv
from typing import List, Optional
from pydantic import BaseModel, Field

# Agno (formerly Phidata) & AI Imports
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.models.deepseek import DeepSeek
from agno.models.google import Gemini
from agno.tools.serpapi import SerpApiTools
from agno.team import Team, TeamMode

# ReportLab PDF
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.colors import HexColor
from io import BytesIO
import re
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from utils import haversine_distance, generate_ics_content

# ── Disk Caching Infrastructure for Performance ──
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
    except Exception:
        pass

_geo_disk_cache = _load_json_cache(GEO_CACHE_FILE)
_dist_disk_cache = _load_json_cache(DIST_CACHE_FILE)


# Pydantic models for structured AI output

class Place(BaseModel):
    name: str = Field(description="Name of the place/attraction")
    distance: Optional[str] = Field(None, description="Distance from hub, e.g. '6 km'")
    drive_time: Optional[str] = Field(None, description="Driving time, e.g. '15 min'")
    explore_time: Optional[str] = Field(None, description="Time needed to explore, e.g. '1.5 hrs'")
    description: str = Field(description="Brief description of the place")
    booking_url: Optional[str] = Field(None, description="Direct booking or detail URL, e.g. 'https://...'")


class DayPlan(BaseModel):
    day: int = Field(description="Day number")
    title: str = Field(description="Day title, e.g. 'Day 1: Arrival in Nainital'")
    inter_city: Optional[str] = Field(None, description="Inter-city travel instructions with distance/time")
    must_visit: List[Place] = Field(default_factory=list, description="Must-visit places for the day")
    optional: List[Place] = Field(default_factory=list, description="Optional places if time allows")
    notes: List[str] = Field(default_factory=list, description="Enrichment tips: food, shopping, cultural tips")


class PlannerOutput(BaseModel):
    days: List[DayPlan] = Field(description="List of day-by-day plans")


class CostItem(BaseModel):
    category: str = Field(description="Cost category, e.g. Accommodation, Food")
    breakdown: str = Field(description="Detailed breakdown of costs")
    total: str = Field(description="Total for this category")


class CostEstimate(BaseModel):
    items: List[CostItem] = Field(description="Breakdown of cost items")
    total: str = Field(description="Grand total for the trip")


# 1. Setup & API Keys
load_dotenv(override=True)
openai_api_key   = os.getenv("OPENAI_API_KEY")
deepseek_api_key = os.getenv("DEEPSEEK_API_KEY")
gemini_api_key   = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
serp_api_key     = os.getenv("SERP_API_KEY")

# Ensure both standard env vars exist for Google GenAI libraries
if gemini_api_key:
    os.environ.setdefault("GOOGLE_API_KEY", gemini_api_key)
    os.environ.setdefault("GEMINI_API_KEY", gemini_api_key)

if not openai_api_key and not deepseek_api_key and not gemini_api_key:
    st.error("🚨 Missing API Keys! Please set GEMINI_API_KEY, OPENAI_API_KEY, or DEEPSEEK_API_KEY in your .env file.")
    st.stop()

st.set_page_config(page_title="AI Spiritual & Nature Planner", page_icon="🏔️", layout="wide")

# 2. Model selector
def get_model(choice):
    if "Gemini" in choice:
        if not gemini_api_key:
            st.error("Gemini API key is not configured. Please set GEMINI_API_KEY in your .env file.")
            st.stop()
        env_gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        if "3.8 Flash" in choice:
            model_id = "gemini-3.8-flash"
        elif "2.5 Pro" in choice or "Pro" in choice:
            model_id = os.getenv("GEMINI_PRO_MODEL", "gemini-2.5-pro")
        elif "2.5 Flash" in choice:
            model_id = "gemini-2.5-flash"
        elif "(" in choice and ")" in choice:
            model_id = choice.split("(")[1].split(")")[0].strip()
        else:
            model_id = env_gemini_model
        return Gemini(id=model_id, api_key=gemini_api_key)
    if "DeepSeek" in choice:
        if not deepseek_api_key:
            st.error("DeepSeek API key is not configured. Please set DEEPSEEK_API_KEY in your .env file.")
            st.stop()
        if "Pro" in choice:
            model_id = "deepseek-v4-pro"
        elif "Flash" in choice:
            model_id = "deepseek-v4-flash"
        else:
            model_id = os.getenv("DEEPSEEK_MODEL_ID", "deepseek-v4-flash")
        return DeepSeek(id=model_id, api_key=deepseek_api_key)
    if not openai_api_key:
        st.error("OpenAI API key is not configured. Please set OPENAI_API_KEY in your .env file.")
        st.stop()
    return OpenAIChat(id="gpt-4o-mini", api_key=openai_api_key)


def get_fallback_model():
    """Returns DeepSeek model as a fallback if DEEPSEEK_API_KEY is configured."""
    if deepseek_api_key:
        model_id = os.getenv("DEEPSEEK_MODEL_ID", "deepseek-chat")
        return DeepSeek(id=model_id, api_key=deepseek_api_key)
    return None


# 3. Geocode single city (with disk cache & parallel support)
@st.cache_data
def _nominatim_query(query):
    try:
        return requests.get(
            f"https://nominatim.openstreetmap.org/search?q={query}&format=json&limit=1",
            headers={"User-Agent": "travel-agent-v3"},
            timeout=10
        ).json()
    except:
        return []

def geocode_city(city):
    city_key = city.strip().lower()
    if city_key in _geo_disk_cache:
        val = _geo_disk_cache[city_key]
        return tuple(val) if val else None

    res = _nominatim_query(f"{city},India") or _nominatim_query(city)
    if res:
        result = (float(res[0]["lon"]), float(res[0]["lat"]), res[0].get("display_name", city))
        _geo_disk_cache[city_key] = result
        _save_json_cache(GEO_CACHE_FILE, _geo_disk_cache)
        return result

    _geo_disk_cache[city_key] = None
    _save_json_cache(GEO_CACHE_FILE, _geo_disk_cache)
    return None

@st.cache_data
def batch_geocode(cities):
    geo_map = {}
    warnings = []
    resolved_names = {}

    with ThreadPoolExecutor(max_workers=min(len(cities), 8)) as executor:
        results = list(executor.map(geocode_city, cities))

    for city, result in zip(cities, results):
        if result:
            lon, lat, display_name = result
            geo_map[city] = (lon, lat, display_name)
            short = display_name.split(",")[0].strip()
            if short.lower() != city.lower():
                warnings.append((city, short))
            resolved_names[city] = short
        else:
            warnings.append((city, None))
            resolved_names[city] = city
    return geo_map, warnings, resolved_names


# 4. Distance between two coord strings (with disk cache)
@st.cache_data
def get_driving_distance(coord_a, coord_b):
    cache_key = f"{coord_a};{coord_b}"
    if cache_key in _dist_disk_cache:
        return _dist_disk_cache[cache_key]

    try:
        url = f"https://router.project-osrm.org/route/v1/driving/{coord_a};{coord_b}?overview=false"
        data = requests.get(url, timeout=10).json()
        dist_km = round(data["routes"][0]["distance"] / 1000, 1)
        _dist_disk_cache[cache_key] = dist_km
        _save_json_cache(DIST_CACHE_FILE, _dist_disk_cache)
        return dist_km
    except:
        return None


# 4b. OSRM Table API Batch Distance Matrix (Single Request for All Pairs!)
def get_osrm_table_matrix(coord_list):
    """
    Fetch 2D distance matrix for a list of 'lon,lat' strings using OSRM Table API in 1 request.
    Returns a dict mapping (coord_a, coord_b) -> distance_km.
    """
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
    except Exception:
        pass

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


# 5. Full route distance (using batch matrix)
@st.cache_data
def get_distance_matrix(locations):
    geo_map, _, _ = batch_geocode(locations)
    coords = [f"{lon},{lat}" for city, (lon, lat, _) in geo_map.items()]
    if len(coords) < 2:
        return 150 * (len(locations) - 1) if len(locations) > 1 else 0

    dist_map = get_osrm_table_matrix(coords)
    total_dist = 0.0
    for i in range(len(coords) - 1):
        total_dist += dist_map.get((coords[i], coords[i+1]), 0.0)
    return round(total_dist, 1)


# 6. Tool function for Planner: lookup driving distance between two cities
def lookup_driving_distance(city_a: str, city_b: str) -> str:
    """
    Get the driving distance and estimated travel time between two Indian cities.
    """
    geo_map, _, _ = batch_geocode([city_a, city_b])
    if city_a not in geo_map or city_b not in geo_map:
        return f"Could not find one or both cities: {city_a}, {city_b}"
    ca = f"{geo_map[city_a][0]},{geo_map[city_a][1]}"
    cb = f"{geo_map[city_b][0]},{geo_map[city_b][1]}"
    d = get_driving_distance(ca, cb)
    if d is None:
        try:
            lon1, lat1 = geo_map[city_a][0], geo_map[city_a][1]
            lon2, lat2 = geo_map[city_b][0], geo_map[city_b][1]
            d = round(haversine_distance(lat1, lon1, lat2, lon2) * 1.3, 1)
        except:
            d = None
    if d:
        time_h = d / 60
        if time_h < 1:
            return f"{d} km (~{int(time_h * 60)} min drive)"
        return f"{d} km (~{time_h:.1f} hr drive)"
    return f"Could not calculate distance between {city_a} and {city_b}"


# 6b. Budget Analyst tools: hotel & flight price search via SerpApi
@st.cache_data(ttl=3600)
def search_hotel_prices(destination: str, check_in_date: str, check_out_date: str) -> str:
    """
    Search current hotel prices for a destination using Google Hotels.
    Call this when you need real-world hotel rates for the budget.
    """
    try:
        if not serp_api_key:
            return "SerpAPI key not available. Cannot search hotel prices."
        params = {
            "engine": "google_hotels",
            "q": destination,
            "check_in_date": check_in_date,
            "check_out_date": check_out_date,
            "currency": "INR",
            "gl": "in",
            "hl": "en",
            "api_key": serp_api_key,
        }
        import serpapi
        search = serpapi.GoogleSearch(params)
        results = search.get_dict()
        properties = results.get("properties", [])
        if not properties:
            return f"No hotel results found for {destination}. Response keys: {list(results.keys())[:8]}"
        summaries = []
        for prop in properties[:6]:
            name = prop.get("name", "Unknown")
            price = prop.get("rate_per_night", {}).get("lowest", prop.get("total_rate", {}).get("extracted_lowest", "N/A"))
            rating = prop.get("rating", prop.get("overall_rating", "N/A"))
            prop_type = prop.get("type", "Hotel")
            if isinstance(price, dict):
                price = price.get("extracted_lowest", str(price))
            summaries.append(f"- {name} ({prop_type}): ~₹{price}/night, rating: {rating}/5")
        return f"Hotel prices in {destination} ({check_in_date} to {check_out_date}):\n" + "\n".join(summaries)
    except Exception as e:
        return f"Error searching hotel prices for {destination}: {e}"


@st.cache_data(ttl=3600)
def search_flight_prices(origin: str, destination: str, date: str, return_date: str = "") -> str:
    """
    Search current flight prices between two cities using Google Flights.
    Call this when you need real-world airfare for the budget.
    """
    try:
        if not serp_api_key:
            return "SerpAPI key not available. Cannot search flight prices."
        params = {
            "engine": "google_flights",
            "departure_id": origin,
            "arrival_id": destination,
            "outbound_date": date,
            "currency": "INR",
            "gl": "in",
            "hl": "en",
            "api_key": serp_api_key,
        }
        if return_date:
            params["return_date"] = return_date
            params["type"] = "1"
        else:
            params["type"] = "2"
        import serpapi
        search = serpapi.GoogleSearch(params)
        results = search.get_dict()
        best_flights = results.get("best_flights", [])
        other_flights = results.get("other_flights", [])
        if not best_flights and not other_flights:
            return f"No flight results found from {origin} to {destination} on {date}. Response keys: {list(results.keys())[:8]}"
        summaries = []
        all_flights = (best_flights + other_flights)[:6]
        for flight in all_flights:
            price = flight.get("price", "N/A")
            duration = flight.get("total_duration", "N/A")
            legs = flight.get("flights", [])
            airline = legs[0].get("airline", "Unknown") if legs else "Unknown"
            departure = legs[0].get("departure_airport", {}).get("time", "") if legs else ""
            arrival = legs[-1].get("arrival_airport", {}).get("time", "") if legs else ""
            stops = len(legs) - 1
            stop_text = "Non-stop" if stops == 0 else f"{stops} stop(s)"
            summaries.append(f"- {airline}: ₹{price} | {stop_text} | {departure}→{arrival} ({duration} min)")
        return f"Flights from {origin} to {destination} on {date}:\n" + "\n".join(summaries)
    except Exception as e:
        return f"Error searching flights from {origin} to {destination}: {e}"


# 7. Route optimizer (using 1 single batch OSRM Table API call)
def optimize_route(start_point, dest_list):
    if len(dest_list) <= 1:
        return dest_list, []
    all_cities = [start_point] + dest_list
    geo_map, warnings, resolved = batch_geocode(all_cities)
    coords = {}
    coord_list = []
    for city, (lon, lat, _) in geo_map.items():
        cstr = f"{lon},{lat}"
        coords[city] = cstr
        coord_list.append(cstr)

    # Fast batch distance matrix in 1 HTTP call!
    dist_matrix = get_osrm_table_matrix(coord_list)

    unvisited = list(dest_list)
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


# 7. PDF colour palette
C_DARK       = HexColor("#2C3E50")
C_DAY        = HexColor("#C0392B")
C_SUMMARY_BG = HexColor("#EAF2F8")
C_RULE       = HexColor("#BDC3C7")
C_BODY       = HexColor("#2C3E50")
C_DIST       = HexColor("#117A65")
C_DESC       = HexColor("#626567")


# 8. PDF styles
def _build_styles():
    return {
        "title": ParagraphStyle(
            "DocTitle", fontSize=26, leading=32, textColor=C_DARK,
            alignment=TA_CENTER, fontName="Helvetica-Bold", spaceAfter=6),
        "subtitle": ParagraphStyle(
            "Subtitle", fontSize=14, leading=18, textColor=HexColor("#7F8C8D"),
            alignment=TA_CENTER, fontName="Helvetica", spaceAfter=20),
        "summary_label": ParagraphStyle(
            "SummaryLabel", fontSize=10, leading=14,
            textColor=HexColor("#7F8C8D"), fontName="Helvetica", spaceAfter=1),
        "summary_value": ParagraphStyle(
            "SummaryValue", fontSize=12, leading=16,
            textColor=C_DARK, fontName="Helvetica-Bold", spaceAfter=0),
        "day_heading": ParagraphStyle(
            "DayHeading", fontSize=16, leading=22, textColor=C_DAY,
            fontName="Helvetica-Bold", spaceBefore=14, spaceAfter=4),
        "section_label": ParagraphStyle(
            "SectionLabel", fontSize=12, leading=16,
            fontName="Helvetica-Bold", spaceBefore=8, spaceAfter=4),
        "place_name": ParagraphStyle(
            "PlaceName", fontSize=12, leading=16, textColor=C_DARK,
            fontName="Helvetica-Bold", spaceAfter=0),
        "place_dist": ParagraphStyle(
            "PlaceDist", fontSize=10, leading=14, textColor=C_DIST,
            fontName="Helvetica", spaceAfter=0),
        "place_desc": ParagraphStyle(
            "PlaceDesc", fontSize=11, leading=15, textColor=C_DESC,
            fontName="Helvetica-Oblique", spaceAfter=8),
        "body": ParagraphStyle(
            "Body", fontSize=12, leading=18, textColor=C_BODY,
            fontName="Helvetica", spaceAfter=4),
        "prose": ParagraphStyle(
            "Prose", fontSize=11, leading=16, textColor=HexColor("#5D6D7E"),
            fontName="Helvetica", spaceAfter=6),
        "inter_city": ParagraphStyle(
            "InterCity", fontSize=12, leading=16, textColor=HexColor("#1A5276"),
            fontName="Helvetica-Bold", spaceBefore=6, spaceAfter=8, leftIndent=8),
    }


# 9. Summary card table
def _summary_table(stats, styles):
    is_drive = stats.get("trip_type") == "Round Trip"
    cost_label = "EST. FUEL COST" if is_drive else "TRIP TYPE"
    cost_value = f"INR {stats.get('cost', 0)}" if is_drive else stats.get("trip_type", "One Way")
    data = [
        [Paragraph("TRANSPORT MODE", styles["summary_label"]),
        Paragraph(f"DISTANCE ({stats.get('trip_type','').upper()})", styles["summary_label"]),
        Paragraph(cost_label,        styles["summary_label"]),
        Paragraph("ORIGIN",          styles["summary_label"])],
        [Paragraph(stats.get("mode", "-"),     styles["summary_value"]),
        Paragraph(f"{stats.get('km', 0)} km", styles["summary_value"]),
        Paragraph(cost_value,                 styles["summary_value"]),
        Paragraph(stats.get("start", "-"),    styles["summary_value"])],
    ]
    tbl = Table(data, colWidths=[4.2*cm, 4*cm, 4.2*cm, 4.2*cm])
    tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), C_SUMMARY_BG),
        ("BOX",           (0, 0), (-1, -1), 0.5, C_RULE),
        ("INNERGRID",     (0, 0), (-1, -1), 0.25, C_RULE),
        ("TOPPADDING",    (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))
    return tbl


# 10. Helpers
def _escape(text):
    return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;"))

def _parse_place_line(content):
    m = re.match(r"^(.+?)\s*\(([^)]+)\)\s*(?:\-\s*(.+))?$", content)
    if m:
        return m.group(1).strip(), m.group(2).strip(), (m.group(3) or "").strip()
    return content, "", ""

def _place_row(name, dist_info, description, styles, is_optional=False):
    rows = []
    bullet     = "○" if is_optional else "●"
    name_color = "#7D6608" if is_optional else "#1A2744"
    rows.append(Paragraph(
        f'<font color="{name_color}"><b>{bullet}  {_escape(name)}</b></font>',
        styles["place_name"]
    ))
    if dist_info:
        rows.append(Paragraph(
            f'<font color="#117A65">    &#8627;  {_escape(dist_info)}</font>',
            styles["place_dist"]
        ))
    if description:
        rows.append(Paragraph(
            f'<font color="#626567">    {_escape(description)}</font>',
            styles["place_desc"]
        ))
    else:
        rows.append(Spacer(1, 4))
    return rows


# 11. Itinerary parser
def _parse_itinerary(plan_text, styles, structured_data=None):
    if structured_data:
        return _parse_itinerary_structured(structured_data, styles)
    return _parse_itinerary_text(plan_text, styles)


def _parse_itinerary_text(plan_text, styles):
    flowables = []
    plan_text = (plan_text
                 .replace("₹", "INR")
                 .replace("\u2014", "-").replace("\u2013", "-")
                 .replace("\u2019", "'").replace("\u2018", "'")
                 .replace("\u201c", '"').replace("\u201d", '"')
                 .replace("\u2192", "->").replace("\u2022", "-")
                 .replace("**", "").replace("---", "").replace("___", ""))
    in_optional = False
    for raw_line in plan_text.split("\n"):
        line = raw_line.strip()
        if line in ("-", "\u2014", "\u2013", "\u2022 \u2014", "\u2022\u2014"):
            continue
        if not line:
            flowables.append(Spacer(1, 3))
            continue
        lo = line.lower()
        if re.match(r"^day\s*\d+", lo):
            in_optional = False
            flowables.append(Spacer(1, 4))
            flowables.append(HRFlowable(width="100%", thickness=1, color=C_DAY, spaceAfter=3))
            flowables.append(Paragraph(_escape(line), styles["day_heading"]))
            continue
        if ("must visit" in lo or "must-visit" in lo or lo.startswith("must")) and not lo.startswith(("-", "*", "\u2022")):
            in_optional = False
            flowables.append(Paragraph(
                '<font color="#1E8449"><b>&#9733;  Must Visit</b></font>',
                styles["section_label"]
            ))
            continue
        if ("extra time" in lo or "optional" in lo) and not lo.startswith(("-", "*", "\u2022")):
            in_optional = True
            flowables.append(Paragraph(
                '<font color="#B7770D"><b>&#9672;  Optional &#8212; If You Have Time</b></font>',
                styles["section_label"]
            ))
            continue
        drive_match = re.match(r"^(drive from .+?)\((.+?)\)(.*)", line, re.IGNORECASE)
        if drive_match:
            label = drive_match.group(1).strip()
            info  = drive_match.group(2).strip()
            rest  = drive_match.group(3).strip()
            flowables.append(Paragraph(
                f'<b><font color="#1A5276">&#128663;  {_escape(label)}'
                f'</font></b><font color="#117A65">({_escape(info)})</font>'
                f'<font color="#1A5276"> {_escape(rest)}</font>',
                styles["inter_city"]
            ))
            continue
        if "cost estimate" in lo:
            flowables.append(Spacer(1, 6))
            flowables.append(HRFlowable(width="100%", thickness=1, color=C_DAY, spaceAfter=4))
            flowables.append(Paragraph(
                '<font color="#1A5276"><b>&#128181;  Estimated Trip Cost</b></font>',
                styles["section_label"]
            ))
            continue
        if lo.startswith("- total"):
            flowables.append(Paragraph(
                f'<font color="#C0392B"><b>{_escape(line[1:].strip())}</b></font>',
                styles["place_name"]
            ))
            continue
        num_match = re.match(r"^(\d+)[.)]\s+(.*)", line)
        if num_match:
            name, dist, desc = _parse_place_line(num_match.group(2))
            flowables.extend(_place_row(name, dist, desc, styles, is_optional=in_optional))
            continue
        if line.startswith(("-", "*", "\u2022", "\u2013")):
            name, dist, desc = _parse_place_line(line[1:].strip())
            flowables.extend(_place_row(name, dist, desc, styles, is_optional=in_optional))
            continue
        if (line.isupper() and len(line) < 80) or re.match(r"^[A-Z].{0,60}:$", line):
            flowables.append(Paragraph(f"<b>{_escape(line)}</b>", styles["body"]))
            continue
        flowables.append(Paragraph(_escape(line), styles["prose"]))
    return flowables


def _parse_itinerary_structured(structured, styles):
    flowables = []
    days = structured.get("days", [])
    for day_data in days:
        day_num = day_data.get("day", "")
        day_title = day_data.get("title", f"Day {day_num}")
        flowables.append(Spacer(1, 4))
        flowables.append(HRFlowable(width="100%", thickness=1, color=C_DAY, spaceAfter=3))
        flowables.append(Paragraph(_escape(day_title), styles["day_heading"]))
        inter_city = day_data.get("inter_city", "")
        if inter_city:
            drive_match = re.match(r"^(drive from .+?)\((.+?)\)(.*)", inter_city, re.IGNORECASE)
            if drive_match:
                label = drive_match.group(1).strip()
                info  = drive_match.group(2).strip()
                rest  = drive_match.group(3).strip()
                flowables.append(Paragraph(
                    f'<b><font color="#1A5276">&#128663;  {_escape(label)}'
                    f'</font></b><font color="#117A65">({_escape(info)})</font>'
                    f'<font color="#1A5276"> {_escape(rest)}</font>',
                    styles["inter_city"]
                ))
            else:
                flowables.append(Paragraph(
                    f'<b><font color="#1A5276">&#128663;  {_escape(inter_city)}</font></b>',
                    styles["inter_city"]
                ))
        must_visit = day_data.get("must_visit", [])
        if must_visit:
            flowables.append(Paragraph(
                '<font color="#1E8449"><b>&#9733;  Must Visit</b></font>',
                styles["section_label"]
            ))
            for place in must_visit:
                name = place.get("name", "")
                dist_parts = []
                if place.get("distance"):
                    dist_parts.append(place["distance"])
                if place.get("drive_time"):
                    dist_parts.append(f"{place['drive_time']} drive")
                if place.get("explore_time"):
                    dist_parts.append(f"{place['explore_time']} to explore")
                dist_info = " | ".join(dist_parts)
                description = place.get("description", "")
                flowables.extend(_place_row(name, dist_info, description, styles, is_optional=False))
        optional = day_data.get("optional", [])
        if optional:
            flowables.append(Paragraph(
                '<font color="#B7770D"><b>&#9672;  Optional &#8212; If You Have Time</b></font>',
                styles["section_label"]
            ))
            for place in optional:
                name = place.get("name", "")
                dist_parts = []
                if place.get("distance"):
                    dist_parts.append(place["distance"])
                if place.get("drive_time"):
                    dist_parts.append(f"{place['drive_time']} drive")
                if place.get("explore_time"):
                    dist_parts.append(f"{place['explore_time']} to explore")
                dist_info = " | ".join(dist_parts)
                description = place.get("description", "")
                flowables.extend(_place_row(name, dist_info, description, styles, is_optional=True))
        notes = day_data.get("notes", [])
        for note in notes:
            if note:
                flowables.append(Paragraph(
                    f'<font color="#5D6D7E">&#128161;  {_escape(note)}</font>',
                    styles["prose"]
                ))
    cost = structured.get("cost_estimate", {})
    if cost:
        flowables.append(Spacer(1, 6))
        flowables.append(HRFlowable(width="100%", thickness=1, color=C_DAY, spaceAfter=4))
        flowables.append(Paragraph(
            '<font color="#1A5276"><b>&#128181;  Estimated Trip Cost</b></font>',
            styles["section_label"]
        ))
        for item in cost.get("items", []):
            cat = item.get("category", "")
            breakdown = item.get("breakdown", "")
            total = item.get("total", "")
            line = f"- {cat}: {breakdown} = {total}" if breakdown else f"- {cat}: {total}"
            flowables.append(Paragraph(_escape(line), styles["prose"]))
        if cost.get("total"):
            flowables.append(Paragraph(
                f'<font color="#C0392B"><b>- TOTAL: {_escape(cost["total"])}</b></font>',
                styles["place_name"]
            ))
    return flowables


# 12. Fallback cost calculator (when AI structured output fails)
def _calculate_fallback_cost(days, budget_level, transport_mode, total_fuel_cost=0):
    """Generate a reasonable CostEstimate when the Budget Analyst AI fails."""
    if budget_level == "Budget":
        hotel_rate = 1200
        food_rate = 500
    elif budget_level == "Mid-Range":
        hotel_rate = 3000
        food_rate = 1000
    else:  # Luxury
        hotel_rate = 8000
        food_rate = 2500

    items = [
        CostItem(category="Accommodation", breakdown=f"₹{hotel_rate}/night x {days} nights", total=f"₹{hotel_rate * days:,}"),
        CostItem(category="Food", breakdown=f"₹{food_rate}/person/day x 2 persons x {days} days", total=f"₹{food_rate * 2 * days:,}"),
    ]

    if transport_mode == "Self-Drive Car" and total_fuel_cost > 0:
        items.append(CostItem(category="Fuel", breakdown="As calculated by app", total=f"₹{total_fuel_cost:,.0f}"))
        items.append(CostItem(category="Local Transport", breakdown="Parking, tolls, local driving", total=f"₹{days * 500:,}"))
    elif transport_mode == "Train":
        # Flat rate for return train tickets (not per-day)
        items.append(CostItem(category="Train Tickets", breakdown="2 persons x round trip (sleeper/3AC)", total="₹3,000"))
        items.append(CostItem(category="Local Transport", breakdown="Auto, cab from station", total=f"₹{days * 400:,}"))
    elif transport_mode == "Flight (Recommended)":
        # Flat rate for return flight tickets (not per-day)
        items.append(CostItem(category="Flight Tickets", breakdown="2 persons x round trip (low-cost carrier)", total="₹10,000"))
        items.append(CostItem(category="Airport Transfers", breakdown="Cab to/from airport", total=f"₹{days * 600:,}"))

    items.append(CostItem(category="Entry Tickets", breakdown="Temples, parks, viewpoints", total=f"₹{days * 500:,}"))
    items.append(CostItem(category="Miscellaneous", breakdown="Shopping, tips, extras", total=f"₹{days * 400:,}"))

    # Calculate total from items
    total_val = 0
    for item in items:
        nums = re.findall(r'\d[\d,]*', item.total)
        if nums:
            total_val += int(nums[-1].replace(',', ''))

    return CostEstimate(
        items=items,
        total=f"₹{total_val:,} (for 2 persons, {days} days, {budget_level} level)"
    )


# 13. Structured data to markdown
def _structured_to_markdown(planner_output, cost_estimate=None):
    lines = []
    for day in planner_output.days:
        lines.append(f"\n## {day.title}\n")
        if day.inter_city:
            lines.append(f"🚗 {day.inter_city}\n")
        if day.must_visit:
            lines.append("\n### ⭐ Must Visit\n")
            for i, p in enumerate(day.must_visit, 1):
                parts = [d for d in [p.distance, p.drive_time, p.explore_time] if d]
                dist_str = f" ({' | '.join(parts)})" if parts else ""
                desc_str = f" - {p.description}" if p.description else ""
                lines.append(f"{i}. {p.name}{dist_str}{desc_str}")
        if day.optional:
            lines.append("\n### ⏳ Optional (If you have time)\n")
            for i, p in enumerate(day.optional, 1):
                parts = [d for d in [p.distance, p.drive_time, p.explore_time] if d]
                dist_str = f" ({' | '.join(parts)})" if parts else ""
                desc_str = f" - {p.description}" if p.description else ""
                lines.append(f"{i}. {p.name}{dist_str}{desc_str}")
        for note in day.notes:
            if note:
                lines.append(f"💡 {note}")
    if cost_estimate:
        lines.append("\n\n### 💰 Estimated Trip Cost\n")
        for item in cost_estimate.items:
            lines.append(f"- {item.category}: {item.total}")
        lines.append(f"\n**- TOTAL: {cost_estimate.total}**")
    return "\n".join(lines)


# 15. Page footer
def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(HexColor("#95A5A6"))
    canvas.drawCentredString(
        A4[0] / 2, 1.2 * cm,
        f"Page {doc.page}  |  Your Spiritual & Nature Itinerary"
    )
    canvas.restoreState()


# 15. Main PDF builder
def generate_improved_pdf(plan_text, stats, structured_data=None):
    buf = BytesIO()
    styles = _build_styles()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2.2*cm, bottomMargin=2.2*cm,
        title="Your Spiritual & Nature Itinerary"
    )
    story = []
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("Your Spiritual &amp; Nature Itinerary", styles["title"]))
    story.append(Paragraph(
        f"A personalised journey from <b>{stats.get('start', 'Home')}</b>",
        styles["subtitle"]
    ))
    story.append(_summary_table(stats, styles))
    story.append(Spacer(1, 0.4*cm))
    story.append(HRFlowable(width="100%", thickness=1.5, color=C_RULE, spaceAfter=8))
    story.extend(_parse_itinerary(plan_text, styles, structured_data=structured_data))
    story.append(Spacer(1, 1*cm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=C_RULE))
    story.append(Spacer(1, 0.2*cm))
    story.append(Paragraph(
        "Have a wonderful journey!",
        ParagraphStyle("end", fontSize=10, alignment=TA_CENTER,
                       textColor=HexColor("#95A5A6"), fontName="Helvetica-Oblique")
    ))
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buf.getvalue()


# 16. Streamlit itinerary renderer
def format_itinerary_ui(text: str):
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if "must visit" in line.lower():
            st.markdown("### ⭐ Must Visit")
        elif "extra time" in line.lower() or "optional" in line.lower():
            st.markdown("### ⏳ Optional (If you have time)")
        elif "cost estimate" in line.lower():
            st.markdown("### 💰 Estimated Trip Cost")
        elif line.lower().startswith("- total"):
            st.markdown(f"**{line[1:].strip()}**")
        elif re.match(r"^day\s*\d+", line.lower()):
            st.markdown(f"## 📅 {line}")
        elif line.startswith("-"):
            st.markdown(f"• {line[1:].strip()}")
        else:
            st.markdown(line)


# 17. Streamlit UI
CSS_STYLE = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

    :root {
        --sunset-terracotta: #c2593f;
        --sunset-terracotta-dark: #9c3b24;
        --sunset-ember: #ea580c;
        --sunset-amber: #d97706;
        --sunset-gold: #f59e0b;
        --sunset-sage: #059669;
        --sunset-slate: #1e293b;
        --sunset-slate-light: #334155;
        --sunset-slate-muted: #64748b;
        --sunset-sand: #fdfbf7;
        --sunset-surface: rgba(255, 255, 255, 0.96);
        --sunset-border: rgba(226, 232, 240, 0.9);
        --sunset-border-accent: rgba(194, 89, 63, 0.25);
        --sunset-shadow-sm: 0 2px 8px rgba(30, 41, 59, 0.04), 0 1px 3px rgba(194, 89, 63, 0.05);
        --sunset-shadow-md: 0 10px 25px -4px rgba(194, 89, 63, 0.10), 0 4px 10px -2px rgba(30, 41, 59, 0.04);
        --sunset-shadow-lg: 0 20px 35px -8px rgba(194, 89, 63, 0.18), 0 8px 16px -4px rgba(30, 41, 59, 0.06);
    }

    .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        letter-spacing: -0.015em;
    }

    /* Table Typography */
    table {
        font-size: 1.02rem !important;
    }
    th {
        font-size: 1.08rem !important;
        font-family: 'Outfit', sans-serif;
    }

    /* Hero Section Card - Warm Sunset Minimalist */
    .hero-container {
        background: linear-gradient(135deg, #231815 0%, #3d221c 35%, #7c3522 70%, #c2593f 100%);
        padding: 3rem 2.5rem;
        border-radius: 20px;
        text-align: center;
        margin-bottom: 2.25rem;
        box-shadow: 0 16px 36px -8px rgba(194, 89, 63, 0.35);
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(255, 245, 235, 0.12);
    }
    .hero-container::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; bottom: 0;
        background: radial-gradient(circle at 80% 20%, rgba(245, 158, 11, 0.25), transparent 55%),
                    radial-gradient(circle at 10% 90%, rgba(234, 88, 12, 0.2), transparent 50%);
        pointer-events: none;
    }
    .hero-pill {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #fef08a !important;
        font-size: 0.85rem !important;
        font-weight: 700 !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        padding: 0.35rem 0.9rem;
        border-radius: 9999px;
        margin-bottom: 0.85rem;
    }
    .hero-title {
        color: #ffffff !important;
        font-size: 2.85rem !important;
        font-weight: 800 !important;
        margin-bottom: 0.6rem !important;
        letter-spacing: -0.025em !important;
        text-shadow: 0 3px 6px rgba(0, 0, 0, 0.3);
    }
    .hero-subtitle {
        color: #fed7aa !important;
        font-size: 1.22rem !important;
        font-weight: 400 !important;
        max-width: 680px;
        margin: 0 auto !important;
        line-height: 1.55;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.15);
    }

    /* Custom Metric Display Cards */
    .custom-metrics-row {
        display: flex;
        gap: 1.25rem;
        margin-bottom: 2rem;
        flex-wrap: wrap;
        width: 100%;
    }
    .custom-metric-card {
        flex: 1;
        min-width: 230px;
        background: var(--background-color);
        background-image: linear-gradient(180deg, rgba(253, 251, 247, 0.05) 0%, rgba(194, 89, 63, 0.03) 100%);
        border: 1px solid var(--sunset-border-accent);
        padding: 1.35rem 1.5rem;
        border-radius: 16px;
        box-shadow: var(--sunset-shadow-sm);
        display: flex;
        align-items: center;
        gap: 1.15rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }
    .custom-metric-card:hover {
        transform: translateY(-3px);
        box-shadow: var(--sunset-shadow-md);
        border-color: rgba(194, 89, 63, 0.45);
    }
    .metric-icon-box {
        font-size: 1.85rem;
        width: 52px;
        height: 52px;
        border-radius: 12px;
        background: rgba(194, 89, 63, 0.12);
        display: flex;
        align-items: center;
        justify-content: center;
        color: #c2593f;
        flex-shrink: 0;
    }
    .metric-content {
        display: flex;
        flex-direction: column;
    }
    .metric-label-text {
        font-size: 0.82rem;
        color: var(--sunset-slate-muted);
        text-transform: uppercase;
        font-weight: 700;
        letter-spacing: 0.06em;
        margin-bottom: 0.2rem;
    }
    .metric-value-text {
        font-size: 1.85rem;
        font-weight: 800;
        font-family: 'Outfit', sans-serif;
        color: var(--text-color);
        margin: 0;
        line-height: 1.15;
    }

    /* Vertical Timeline Container */
    .timeline-wrapper {
        position: relative;
        padding-left: 2rem;
        margin-left: 1rem;
        border-left: 2px dashed rgba(194, 89, 63, 0.35);
        display: flex;
        flex-direction: column;
        gap: 2rem;
        margin-top: 1.5rem;
        margin-bottom: 2rem;
    }

    /* Day Plan Styled Card */
    .day-card {
        background: var(--background-color);
        border: 1px solid rgba(194, 89, 63, 0.16);
        border-radius: 18px;
        padding: 1.75rem 2rem;
        box-shadow: var(--sunset-shadow-sm);
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        position: relative;
    }
    .day-card:hover {
        border-color: rgba(194, 89, 63, 0.38);
        box-shadow: var(--sunset-shadow-md);
    }
    .timeline-dot {
        position: absolute;
        left: -2.82rem;
        top: 2rem;
        width: 20px;
        height: 20px;
        border-radius: 50%;
        background: #c2593f;
        border: 4px solid var(--background-color);
        box-shadow: 0 0 0 2px rgba(194, 89, 63, 0.4);
    }
    .day-header {
        border-bottom: 1px solid rgba(194, 89, 63, 0.12);
        padding-bottom: 0.85rem;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .day-number-badge {
        background: linear-gradient(135deg, #c2593f 0%, #ea580c 100%);
        color: #ffffff !important;
        padding: 0.35rem 0.95rem;
        border-radius: 9999px;
        font-weight: 800;
        font-size: 0.85rem;
        letter-spacing: 0.04em;
        box-shadow: 0 3px 8px rgba(194, 89, 63, 0.28);
    }
    .day-title-text {
        font-size: 1.55rem;
        font-weight: 800;
        font-family: 'Outfit', sans-serif;
        color: var(--text-color);
        margin: 0;
        letter-spacing: -0.015em;
    }

    /* Inter-city banner */
    .inter-city-banner {
        background: rgba(194, 89, 63, 0.07);
        border: 1px solid rgba(194, 89, 63, 0.22);
        color: #c2593f;
        font-weight: 700;
        padding: 0.75rem 1rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-size: 0.98rem;
    }
    
    /* Interactive Collapsible Place Cards */
    .place-list-container {
        display: flex;
        flex-direction: column;
        gap: 0.9rem;
        margin-bottom: 1.25rem;
    }
    .sunset-place-details {
        background: var(--secondary-background-color);
        border: 1px solid rgba(194, 89, 63, 0.15);
        border-left: 4px solid #c2593f;
        border-radius: 0 14px 14px 0;
        padding: 0.9rem 1.15rem;
        transition: all 0.2s ease;
    }
    .sunset-place-details[open] {
        background: var(--background-color);
        box-shadow: var(--sunset-shadow-sm);
        border-color: rgba(194, 89, 63, 0.28);
        border-left: 4px solid #c2593f;
    }
    .sunset-place-details.optional {
        border-left-color: #f59e0b;
    }
    .sunset-place-details.optional[open] {
        border-left-color: #f59e0b;
    }
    .sunset-place-summary {
        list-style: none;
        cursor: pointer;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.65rem;
        font-weight: 700;
        user-select: none;
    }
    .sunset-place-summary::-webkit-details-marker {
        display: none;
    }
    .place-summary-left {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-size: 1.12rem;
        color: var(--text-color);
        font-family: 'Outfit', sans-serif;
    }
    .place-indicator-dot {
        width: 9px;
        height: 9px;
        border-radius: 50%;
        background: #c2593f;
        display: inline-block;
        flex-shrink: 0;
    }
    .optional .place-indicator-dot {
        background: #f59e0b;
    }
    .place-summary-right {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        flex-wrap: wrap;
    }
    .place-badge {
        font-size: 0.8rem;
        font-family: 'Plus Jakarta Sans', sans-serif;
        background: rgba(194, 89, 63, 0.08);
        color: #c2593f;
        border: 1px solid rgba(194, 89, 63, 0.18);
        padding: 0.2rem 0.6rem;
        border-radius: 20px;
        font-weight: 600;
        white-space: nowrap;
    }
    .optional .place-badge {
        background: rgba(245, 158, 11, 0.08);
        color: #d97706;
        border-color: rgba(245, 158, 11, 0.2);
    }
    .chevron-icon {
        font-size: 0.9rem;
        color: var(--sunset-slate-muted);
        transition: transform 0.2s ease;
        margin-left: 0.25rem;
    }
    .sunset-place-details[open] .chevron-icon {
        transform: rotate(180deg);
        color: #c2593f;
    }
    .sunset-place-body {
        margin-top: 0.85rem;
        padding-top: 0.85rem;
        border-top: 1px dashed rgba(194, 89, 63, 0.14);
        display: flex;
        flex-direction: column;
        gap: 0.75rem;
    }
    .place-description-text {
        font-size: 1.02rem;
        color: var(--text-color);
        opacity: 0.92;
        line-height: 1.5;
        margin: 0;
    }
    .cultural-context-box {
        background: rgba(245, 158, 11, 0.07);
        border-left: 3px solid #d97706;
        padding: 0.65rem 0.95rem;
        border-radius: 0 8px 8px 0;
        font-size: 0.94rem;
        color: var(--text-color);
        line-height: 1.45;
    }
    .cultural-context-box strong {
        color: #b45309;
        font-weight: 700;
    }
    .sunset-book-cta {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        background: linear-gradient(135deg, #c2593f 0%, #ea580c 100%);
        color: #ffffff !important;
        padding: 0.4rem 1rem;
        border-radius: 8px;
        text-decoration: none !important;
        font-weight: 600;
        font-size: 0.88rem;
        width: fit-content;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
        box-shadow: 0 3px 6px rgba(194, 89, 63, 0.2);
    }
    .sunset-book-cta:hover {
        transform: translateY(-1px);
        box-shadow: 0 6px 12px rgba(194, 89, 63, 0.3);
        color: #ffffff !important;
    }

    /* Enrichment / Notes Box */
    .enrichment-box {
        margin-top: 1.25rem;
        background: rgba(5, 150, 105, 0.06);
        border: 1px solid rgba(5, 150, 105, 0.2);
        border-radius: 12px;
        padding: 1rem 1.25rem;
    }
    .enrichment-title {
        font-weight: 700;
        color: #047857;
        font-size: 0.95rem;
        margin-bottom: 0.4rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
    .enrichment-item {
        font-size: 0.92rem;
        margin-bottom: 0.35rem;
        opacity: 0.9;
        line-height: 1.45;
    }

    /* Route preview horizontal flow */
    .route-flow {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        flex-wrap: wrap;
        background: var(--secondary-background-color);
        padding: 0.9rem 1.15rem;
        border-radius: 14px;
        border: 1px dashed rgba(194, 89, 63, 0.25);
        margin-bottom: 1.5rem;
    }
    .route-node {
        background: var(--background-color);
        border: 1px solid rgba(194, 89, 63, 0.2);
        padding: 0.4rem 0.8rem;
        border-radius: 8px;
        font-size: 0.95rem;
        font-weight: 700;
        color: var(--text-color);
        box-shadow: var(--sunset-shadow-sm);
        transition: transform 0.15s ease;
    }
    .route-node:hover {
        transform: translateY(-1px);
        border-color: #c2593f;
    }
    .route-arrow {
        color: #c2593f;
        font-weight: 800;
        font-size: 1.15rem;
    }
    
    /* Button overrides - Terracotta Ember Warmth */
    div.stButton > button {
        background: linear-gradient(135deg, #c2593f 0%, #ea580c 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.65rem 1.65rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.01em !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 4px 14px rgba(194, 89, 63, 0.28) !important;
    }
    div.stButton > button:hover {
        background: linear-gradient(135deg, #dc6843 0%, #f97316 100%) !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 18px rgba(194, 89, 63, 0.4) !important;
    }
    div.stButton > button:active {
        transform: scale(0.98) !important;
    }

    /* Modern Styled Budget Box */
    .budget-card {
        border: 1px solid rgba(194, 89, 63, 0.2);
        border-radius: 16px;
        padding: 1.75rem 2rem;
        margin-top: 1rem;
        background: var(--background-color);
        box-shadow: var(--sunset-shadow-sm);
    }
    .budget-header-title {
        font-family: 'Outfit', sans-serif;
        font-weight: 800;
        font-size: 1.5rem;
        margin-top: 0;
        margin-bottom: 1.25rem;
        color: var(--text-color);
    }
    .budget-table {
        width: 100%;
        border-collapse: collapse;
        text-align: left;
    }
    .budget-table th {
        padding: 12px 14px;
        font-weight: 700;
        border-bottom: 2px solid rgba(194, 89, 63, 0.25);
        color: var(--text-color);
    }
    .budget-table td {
        padding: 13px 14px;
    }
    .budget-row-total {
        font-weight: 800;
        font-size: 1.15rem;
        background: rgba(194, 89, 63, 0.07);
        border-top: 2px solid rgba(194, 89, 63, 0.3);
    }
</style>
"""

st.markdown(CSS_STYLE, unsafe_allow_html=True)

st.markdown("""
<div class="hero-container">
    <div class="hero-pill">✨ Intelligent Spiritual & Nature Journeys</div>
    <div class="hero-title">🏔️ Smart AI Spiritual & Nature Planner</div>
    <div class="hero-subtitle">Curate optimized routes, transparent budgets, and profound cultural journeys with agentic AI intelligence.</div>
</div>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    start_point  = st.text_input("🏠 Home Location (e.g. Surat)", value="Surat")
    destinations = st.text_area("📍 Destination List", value="", height=120,
                                placeholder="Enter destinations (one per line)\ne.g.\nKainchi Dham\nNainital\nHanuman Garhi")
    dest_list    = [d.strip() for d in destinations.splitlines() if d.strip()]

with col2:
    transport_mode = st.selectbox("✈️ Travel Via", ["Self-Drive Car", "Flight (Recommended)", "Train"])
    days           = st.slider("📅 Trip Duration", 1, 15, 8)

    # Brain Model options dynamically ordered by configured credentials & preference
    env_gemini = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    ai_provider = os.getenv("AI_PROVIDER", "").lower()
    gemini_options = [f"Gemini Flash ({env_gemini})", "Gemini Pro"]
    deepseek_options = ["DeepSeek V4 Flash", "DeepSeek V4 Pro", "DeepSeek Chat"]
    openai_options = ["GPT-4o-mini"]

    model_options = []
    if ai_provider == "gemini" or (gemini_api_key and not deepseek_api_key and not openai_api_key):
        if gemini_api_key:
            model_options.extend(gemini_options)
        if deepseek_api_key:
            model_options.extend(deepseek_options)
        if openai_api_key:
            model_options.extend(openai_options)
    elif deepseek_api_key:
        model_options.extend(deepseek_options)
        if gemini_api_key:
            model_options.extend(gemini_options)
        if openai_api_key:
            model_options.extend(openai_options)
    else:
        if gemini_api_key:
            model_options.extend(gemini_options)
        if openai_api_key:
            model_options.extend(openai_options)
        if deepseek_api_key:
            model_options.extend(deepseek_options)

    if not model_options:
        model_options = [f"Gemini Flash ({env_gemini})", "DeepSeek V4 Flash", "GPT-4o-mini"]

    model_choice   = st.selectbox("🤖 Brain Model", model_options)
    budget_level   = st.selectbox("💰 Budget Level", ["Budget", "Mid-Range", "Luxury"])

with col3:
    base_fuel_price  = st.number_input("Current Fuel Price (INR/L)", value=96.50, step=0.50, format="%.2f")
    base_mileage     = st.number_input("Vehicle Mileage (km/L)",     value=17.50, step=0.50, format="%.1f")
    auto_optimize    = st.checkbox("🔀 Auto-optimize route order", value=True,
                                   help="Reorders cities by road proximity to avoid backtracking")
    final_fuel_price = base_fuel_price + 0.50
    final_mileage    = base_mileage    + 0.50


# Show optimized route preview
if dest_list and start_point:
    geo_map, geo_warnings, resolved = batch_geocode([start_point] + dest_list)
    for original, resolved_name in geo_warnings:
        if resolved_name:
            st.info(f"✏️  **{original}** → resolved as **{resolved_name}**")
        else:
            st.warning(f"⚠️  Could not find **{original}** on the map. Please check the spelling.")
    if auto_optimize and transport_mode == "Self-Drive Car" and len(dest_list) > 1:
        if st.session_state.get("last_dest_list") != dest_list:
            with st.spinner("🔀 Optimizing route order\u2026"):
                optimized_list, route_warnings = optimize_route(start_point, dest_list)
            st.session_state.optimized_list = optimized_list
            st.session_state.last_dest_list = dest_list
            st.session_state.route_warnings = route_warnings
        else:
            optimized_list = st.session_state.get("optimized_list", dest_list)
        dest_list = optimized_list
        route_names = [resolved.get(start_point, start_point)]
        route_names += [resolved.get(d, d) for d in dest_list]
        route_names.append(resolved.get(start_point, start_point))
        
        # Render modern route flow
        route_nodes_html = "".join([f'<span class="route-node">{n}</span><span class="route-arrow">→</span>' for n in route_names[:-1]]) + f'<span class="route-node">{route_names[-1]}</span>'
        st.markdown(f'<div class="route-flow"><span style="font-weight: 700; color: #3b82f6; margin-right: 0.5rem;">🗺️ Route:</span>{route_nodes_html}</div>', unsafe_allow_html=True)
        st.caption("📐 Route automatically optimized for shortest driving distance")
    else:
        st.session_state.pop("optimized_list", None)
        st.session_state.pop("last_dest_list", None)
        st.session_state.pop("route_warnings", None)
        route_names = [resolved.get(start_point, start_point)]
        route_names += [resolved.get(d, d) for d in dest_list]
        if transport_mode == "Self-Drive Car":
            route_names.append(resolved.get(start_point, start_point))
            
        # Render modern route flow
        route_nodes_html = "".join([f'<span class="route-node">{n}</span><span class="route-arrow">→</span>' for n in route_names[:-1]]) + f'<span class="route-node">{route_names[-1]}</span>'
        st.markdown(f'<div class="route-flow"><span style="font-weight: 700; color: #3b82f6; margin-right: 0.5rem;">🗺️ Route:</span>{route_nodes_html}</div>', unsafe_allow_html=True)


# 18. Run planner — Agentic Team Orchestration
if st.button("🗺️ Create My Plan & Optimize Route"):
    if not dest_list:
        st.warning("Please enter at least one destination.")
    else:
        if transport_mode == "Self-Drive Car":
            dest_list = st.session_state.get("optimized_list", dest_list)
        route_str = " → ".join([start_point] + dest_list)
        dest_str = " → ".join(dest_list)

        with st.status("🤖 Agentic Team: Research → Plan → Budget...", expanded=True) as status:

            is_self_drive = transport_mode == "Self-Drive Car"
            total_km = 0
            total_fuel_cost = 0

            if is_self_drive:
                round_trip_locations = [start_point] + dest_list + [start_point]
                total_km = get_distance_matrix(round_trip_locations)
                if total_km is None:
                    st.error("⚠️ Could not calculate driving distance. Please check your destination names and try again.")
                    status.update(label="❌ Distance Calculation Failed", state="error")
                    st.stop()
                total_fuel_cost = round((total_km / final_mileage) * final_fuel_price, 2)
                st.write(f"📍 Total driving distance: {total_km} km")
            else:
                one_way_locations = [start_point] + dest_list
                total_km = get_distance_matrix(one_way_locations)
                if total_km is None:
                    st.error("⚠️ Could not calculate driving distance. Please check your destination names and try again.")
                    status.update(label="❌ Distance Calculation Failed", state="error")
                    st.stop()
                st.write(f"📍 Approximate distance to region: {total_km} km (one way)")

            fuel_context = (
                f"The app calculates fuel cost as: ₹{total_fuel_cost} "
                f"({total_km} km ÷ {final_mileage} km/L × ₹{final_fuel_price}/L). "
                f"Use this EXACT figure for the Fuel item in the cost breakdown."
            ) if is_self_drive else "Do NOT include fuel costs when transport is not Self-Drive."

            transport_context = f"Mode: {transport_mode}. "
            if transport_mode == "Train":
                transport_context += (
                    "Identify the nearest major railway junction (typically within 50 km of the first destination). "
                    "Suggest train timing (overnight vs daytime), journey duration from origin city, and station-to-city last-mile options "
                    "(prepaid taxi INR 500-1500, shared cab INR 200-500 per person, local bus). "
                    "Mention approximate train fare range for 2 persons."
                )
            elif transport_mode == "Flight (Recommended)":
                transport_context += (
                    "Identify the nearest functional airport (domestic/international). "
                    "Mention typical flight duration from major Indian cities (Delhi, Mumbai, Bangalore). "
                    "Suggest airport transfer options (prepaid taxi, app cab, shuttle bus). "
                    "Recommend morning arrivals to maximize Day 1 sightseeing. "
                    "Mention approximate flight fare range for 2 persons."
                )
            else:
                transport_context += f"Total round trip: {total_km} km. Warn if over 500 km (recommend breaks). Include road condition tips."

            # ── Build shared tool list ──
            shared_tools = [SerpApiTools(api_key=serp_api_key)] if serp_api_key else []

            # ── Agent 1: Researcher ──
            researcher_tools = list(shared_tools)
            researcher_instr = [
                f"For each destination in this list: {dest_str}, research top attractions, activities, and accommodations.",
                f"CRITICAL: Do NOT research or generate search queries for the starting point / origin city ({start_point}). We only need tourist information for the destinations themselves.",
            ]
            if serp_api_key:
                researcher_instr.append("USE the search_google tool to search for web details.")
            else:
                researcher_instr.append("(No web search available — use your training knowledge to recommend places.)")
            researcher_instr += [
                "Search for: top tourist attractions, famous local food and eateries, and cultural/religious sites.",
                "Return a concise summary per destination with the most useful, practical information.",
                "Focus on quality — return only verified, specific recommendations.",
                "Include distance from city center or hub where relevant.",
            ]

            def _build_planning_team(model_instance):
                r_agent = Agent(
                    name="Researcher",
                    model=model_instance,
                    tools=researcher_tools,
                    description="You are a world-class travel researcher. Search the web for up-to-date information on tourist attractions, food, packages, and cultural sites.",
                    instructions=researcher_instr,
                    add_datetime_to_context=True,
                )
                p_agent = Agent(
                    name="Planner",
                    model=model_instance,
                    tools=planner_tools,
                    output_schema=PlannerOutput,
                    structured_outputs=True,
                    description="You are a senior travel planner. Create a detailed day-by-day itinerary with places, timings, and enrichment notes.",
                    instructions=[
                        f"Destinations to Visit: {dest_str}. Follow this order. The trip starts from the origin/home city: {start_point}.",
                        "CRITICAL: Do NOT plan sightseeing, hotel stays, or local activities in the starting origin city itself. Treat it strictly as the starting location.",
                        f"Day 1 must represent travel from the origin city ({start_point}) to the first destination ({dest_list[0]}). Sightseeing and local tours must start only when reaching the destination.",
                        f"Duration: {days} days. Budget: {budget_level}.",
                        transport_context,
                        "For EACH day include:",
                        "  - Must-visit places (with distance, drive_time, explore_time, description, booking_url if available)",
                        "  - Optional places if time allows (same fields)",
                        "  - Inter-city travel instructions with distance and time",
                        "  - Enrichment notes: food tips, local specialties, cultural advice",
                        "CRITICAL: For EVERY place, include brief HISTORICAL or CULTURAL significance in the description. "
                        "Examples: 'Built in 1842 by the British', 'Ancient temple dating to the 9th century', "
                        "'Site associated with Swami Vivekananda', 'Mughal-era garden from the 16th century', "
                        "'Birthplace of famous poet XYZ', 'Battle site from the 1857 war of independence'.",
                        "Assume 10 hours/day. Max 4-5 activities per day. Group nearby places.",
                        "For EVERY place include distance from hub and time needed.",
                        "Distances in km, times in minutes/hours. Be specific and realistic.",
                        "You have a lookup_driving_distance tool — use it to verify distances between places.",
                        "You have web search — use it to look up specific place details if you need more info.",
                    ],
                    add_datetime_to_context=True,
                )
                b_agent = Agent(
                    name="Budget Analyst",
                    model=model_instance,
                    tools=budget_tools,
                    output_schema=CostEstimate,
                    structured_outputs=True,
                    description="You are a precise budget analyst. Calculate trip costs with realistic breakdowns for Indian travel.",
                    instructions=[
                        f"Trip: {days} days, {budget_level} budget, for 2 persons (couple sharing expenses).",
                        f"Origin City (Home): {start_point}.",
                        f"Destinations visited: {dest_str}.",
                        "Account for travel expenses starting from the origin city to the destinations, and returning back to the origin city at the end of the trip.",
                        "Do NOT estimate lodging, hotel stays, or local meal expenses for the starting origin city itself.",
                        fuel_context,
                        "Budget = dhabas, budget hotels INR 800-1500/night, shared cabs.",
                        "Mid-Range = decent hotels INR 2000-4000/night, private cab, restaurants.",
                        "Luxury = resorts INR 6000-12000/night, private AC cab, fine dining.",
                        f"Accommodation: exactly {days} nights (one room for 2 persons).",
                        "Each item is TOTAL for 2 persons, NOT per person.",
                        "Categories: Accommodation, Food, Fuel (if self-drive), Local Transport, Entry Tickets, Miscellaneous.",
                        "For Train: include train ticket cost, NOT fuel.",
                        "For Flight: include flight ticket cost, NOT fuel. Also include airport transfer costs.",
                        "For Self-Drive: include the exact fuel figure provided above.",
                        "Use realistic 2025 Indian travel rates.",
                        "Verify math: sum of all items must equal the total.",
                        "You have search_hotel_prices tool — USE IT to look up real hotel rates per destination and check_in/check_out dates.",
                        "You have search_flight_prices tool — USE IT to look up current airfare when transport mode is Flight.",
                    ],
                    add_datetime_to_context=True,
                )
                return Team(
                    name="Travel Planning Team",
                    mode=TeamMode.coordinate,
                    model=model_instance,
                    members=[r_agent, p_agent, b_agent],
                    description="You are a senior travel planning coordinator that delegates to specialized AI agents.",
                    instructions=[
                        "You coordinate a team of 3 specialized agents to plan a complete trip.",
                        "",
                        "WORKFLOW — Follow this EXACT order, one step at a time:",
                        "1. CALL THE RESEARCHER FIRST — Pass the destinations list and trip details.",
                        "   - The Researcher will search the web and return a research summary.",
                        "   - WAIT for the Researcher to finish before proceeding.",
                        "2. CALL THE PLANNER SECOND — Pass the research results and all trip context.",
                        "   - The Planner will create a structured day-by-day itinerary.",
                        "   - The Planner has tools for distance lookups and web search.",
                        "   - WAIT for the Planner to finish before proceeding.",
                        "3. CALL THE BUDGET ANALYST LAST — Pass the itinerary and transport details.",
                        "   - The Budget Analyst will calculate the total trip cost.",
                        "   - The Budget Analyst has web search to look up current prices.",
                        "",
                        "IMPORTANT RULES:",
                        "- Do NOT skip any member. All 3 are required for a complete plan.",
                        "- Do NOT reorder destinations. Follow the exact route provided.",
                        "- Share the full context between members so each has all the info they need.",
                        f"- Destinations to Visit: {dest_str}",
                        f"- Starting Origin City (Home): {start_point}",
                        f"- Duration: {days} days",
                        f"- Budget: {budget_level}",
                        f"- Transport: {transport_mode}",
                    ],
                    share_member_interactions=True,
                    add_member_tools_to_context=True,
                    markdown=True,
                    add_datetime_to_context=True,
                    show_members_responses=False,
                    max_iterations=12,
                )

            # ── Run the Team with DeepSeek fallback ──
            st.write(f"🤖 Team coordinating: Researcher → Planner → Budget Analyst...")

            team_prompt = (
                f"Plan a complete {days}-day trip from the origin city {start_point} to these destinations: {dest_str}.\n\n"
                f"Trip details:\n"
                f"- Duration: {days} days\n"
                f"- Budget level: {budget_level}\n"
                f"- Transport mode: {transport_mode}\n"
                f"- Total distance: {total_km} km\n"
                f"- Fuel cost (if applicable): ₹{total_fuel_cost}\n"
                f"- Fuel price used: ₹{final_fuel_price}/L\n"
                f"- Mileage used: {final_mileage} km/L\n\n"
                f"{transport_context}\n\n"
                f"{fuel_context}\n\n"
                f"Follow the workflow: Research first, then Plan, then Budget. Do NOT skip any step."
            )

            def _is_team_error(res):
                if res is None:
                    return True
                content_str = str(getattr(res, "content", ""))
                has_quota_err = (
                    "RESOURCE_EXHAUSTED" in content_str
                    or "prepayment credits" in content_str
                    or "Rate limit" in content_str
                    or '"code": 429' in content_str
                )
                no_members_with_error = (
                    not getattr(res, "member_responses", None)
                    and ('"error":' in content_str or "status_code: 429" in content_str)
                )
                return has_quota_err or no_members_with_error

            primary_model = get_model(model_choice)
            team = _build_planning_team(primary_model)
            team_result = None

            try:
                team_result = team.run(team_prompt)
                if _is_team_error(team_result):
                    raise RuntimeError(f"Primary model response error: {team_result.content if team_result else 'No response'}")
            except Exception as primary_err:
                fallback_model = get_fallback_model()
                if fallback_model and ("DeepSeek" not in model_choice):
                    st.warning(f"⚠️ Primary model ({model_choice}) encountered a quota or service issue. Automatically falling back to DeepSeek...")
                    fallback_team = _build_planning_team(fallback_model)
                    try:
                        team_result = fallback_team.run(team_prompt)
                        if _is_team_error(team_result):
                            raise RuntimeError(f"DeepSeek fallback error: {team_result.content if team_result else 'No response'}")
                        st.success("✅ Fallback to DeepSeek completed successfully!")
                    except Exception as fb_err:
                        st.error(f"🚨 Both primary ({model_choice}) and DeepSeek fallback failed: {fb_err}")
                        status.update(label="❌ Planning Failed", state="error")
                        st.stop()
                else:
                    err_msg = str(primary_err)
                    if "prepayment credits are depleted" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                        st.error("🚨 **Google Gemini Quota / Prepayment Error:**\n\n"
                                 "Your Google AI Studio project's prepayment credits are depleted or quota has been reached. "
                                 "Please visit [Google AI Studio Projects](https://ai.studio/projects) to manage your credits/billing, "
                                 "or set DEEPSEEK_API_KEY in your .env file as a fallback.")
                    else:
                        st.error(f"🚨 Error running Agentic Team: {primary_err}")
                    status.update(label="❌ Planning Failed", state="error")
                    st.stop()

            # ── Extract structured outputs from member responses ──
            planner_output = None
            cost_estimate = None
            team_text_output = team_result.content if team_result.content else ""

            if team_result.member_responses:
                for member_resp in team_result.member_responses:
                    content = getattr(member_resp, "content", None)
                    if content is None:
                        continue
                    if isinstance(content, PlannerOutput):
                        planner_output = content
                        st.write("✅ Planner returned structured itinerary")
                    elif isinstance(content, CostEstimate):
                        cost_estimate = content
                        st.write("✅ Budget Analyst returned structured costs")
                    elif isinstance(content, dict):
                        # Try to parse as PlannerOutput or CostEstimate
                        if "days" in content:
                            try:
                                planner_output = PlannerOutput.model_validate(content)
                                st.write("✅ Planner itinerary extracted from dict")
                            except Exception:
                                pass
                        elif "items" in content and "total" in content:
                            try:
                                cost_estimate = CostEstimate.model_validate(content)
                                st.write("✅ Budget extracted from dict")
                            except Exception:
                                pass

            # Fallback: try to extract PlannerOutput from team text output
            if planner_output is None and team_text_output:
                try:
                    import json
                    # Look for JSON-like content in the text
                    json_match = re.search(r'```json\s*({.*?})\s*```', team_text_output, re.DOTALL)
                    if json_match:
                        data = json.loads(json_match.group(1))
                        if "days" in data:
                            planner_output = PlannerOutput.model_validate(data)
                except Exception:
                    pass

            # If still no structured output, extract what we can from text
            if planner_output is None:
                st.write("⚠️ Structured itinerary not available — showing text summary")
                planner_output = PlannerOutput(days=[
                    DayPlan(day=1, title="Your Trip Itinerary", notes=[team_text_output[:2000]])
                ])

            if cost_estimate is None:
                st.write("⚠️ AI budget calculation unavailable — showing app-generated estimate instead")
                cost_estimate = _calculate_fallback_cost(days, budget_level, transport_mode, total_fuel_cost)

            # ── Store results ──
            st.session_state.plan = _structured_to_markdown(planner_output, cost_estimate)
            st.session_state.plan_structured = {
                "days": [d.model_dump() for d in planner_output.days],
                "cost_estimate": cost_estimate.model_dump()
            }

            st.session_state.stats = {
                "km":          total_km,
                "cost":        total_fuel_cost if is_self_drive else 0,
                "start":       start_point,
                "price_used":  final_fuel_price,
                "mileage_used": final_mileage,
                "mode":        transport_mode,
                "trip_type":   "Round Trip" if is_self_drive else "One Way",
            }
            status.update(label="✅ Itinerary Optimized!", state="complete")


# 19. Result display
if "plan" in st.session_state:
    st.markdown("---")
    
    # Modern Metrics Display
    is_self_drive = st.session_state.stats['mode'] == "Self-Drive Car"
    distance_label = f"Round Trip Distance" if is_self_drive else "Total Road Distance"
    distance_val = f"{st.session_state.stats['km']} km"
    
    metrics_html = (
        f'<div class="custom-metrics-row">'
        f'<div class="custom-metric-card">'
        f'<div class="metric-icon-box">🗺️</div>'
        f'<div class="metric-content">'
        f'<span class="metric-label-text">{distance_label}</span>'
        f'<span class="metric-value-text">{distance_val}</span>'
        f'</div>'
        f'</div>'
    )
    if is_self_drive:
        fuel_cost_val = f"₹{st.session_state.stats['cost']}"
        metrics_html += (
            f'<div class="custom-metric-card">'
            f'<div class="metric-icon-box">⛽</div>'
            f'<div class="metric-content">'
            f'<span class="metric-label-text">Est. Fuel Cost</span>'
            f'<span class="metric-value-text">{fuel_cost_val}</span>'
            f'</div>'
            f'</div>'
        )
    metrics_html += "</div>"
    st.markdown(metrics_html, unsafe_allow_html=True)
    st.info(f"💡 Strategy: Traveling via **{st.session_state.stats['mode']}**")

    # Render with modern tabs
    tab_itinerary, tab_budget, tab_export = st.tabs(["📅 Daily Itinerary", "💰 Budget Breakdown", "📤 Export Options"])
    
    with tab_itinerary:
        structured_data = st.session_state.get("plan_structured")
        if structured_data and "days" in structured_data and len(structured_data["days"]) > 0:
            days_html_list = []
            for day in structured_data["days"]:
                day_num = day.get("day", 1)
                day_title = day.get("title", f"Day {day_num}")
                inter_city = day.get("inter_city", "")
                
                inter_city_html = f'<div class="inter-city-banner"><span>🚗</span> <span>{inter_city}</span></div>' if inter_city else ''
                
                must_visit_html = ''
                if day.get("must_visit"):
                    must_visit_html += '<div style="margin-top: 1.25rem; margin-bottom: 0.65rem;"><span style="color: #c2593f; font-weight: 800; font-size: 0.98rem; text-transform: uppercase; letter-spacing: 0.05em;">⭐ Must-Visit Highlights</span></div>'
                    must_visit_html += '<div class="place-list-container">'
                    for p in day["must_visit"]:
                        name = p.get("name", "")
                        desc = p.get("description", "")
                        booking_url = p.get("booking_url", "")
                        
                        badges = []
                        if p.get("explore_time"):
                            badges.append(f'<span class="place-badge">⏱️ {p.get("explore_time")}</span>')
                        if p.get("distance"):
                            badges.append(f'<span class="place-badge">📍 {p.get("distance")}</span>')
                        if p.get("drive_time"):
                            badges.append(f'<span class="place-badge">🚗 {p.get("drive_time")}</span>')
                        badges_html = "".join(badges)
                        
                        cultural_match = re.search(r'(built in [^.]+?\.|ancient [^.]+?\.|dating to [^.]+?\.|associated with [^.]+?\.|historical significance:?[^.]+?\.|cultural significance:?[^.]+?\.)', desc, re.IGNORECASE)
                        cultural_html = ''
                        if cultural_match:
                            cultural_html = f'<div class="cultural-context-box"><strong>🏛️ Cultural & Historical Heritage:</strong> {cultural_match.group(0).strip()}</div>'
                            
                        booking_html = f'<div style="margin-top: 0.5rem;"><a href="{booking_url}" target="_blank" class="sunset-book-cta">🎟️ Book / Official Details &rarr;</a></div>' if booking_url else ''
                        
                        must_visit_html += (
                            f'<details class="sunset-place-details" open>'
                            f'<summary class="sunset-place-summary">'
                            f'<div class="place-summary-left">'
                            f'<span class="place-indicator-dot"></span>'
                            f'<span class="place-name-text">{name}</span>'
                            f'</div>'
                            f'<div class="place-summary-right">'
                            f'{badges_html}'
                            f'<span class="chevron-icon">▼</span>'
                            f'</div>'
                            f'</summary>'
                            f'<div class="sunset-place-body">'
                            f'<p class="place-description-text">{desc}</p>'
                            f'{cultural_html}'
                            f'{booking_html}'
                            f'</div>'
                            f'</details>'
                        )
                    must_visit_html += '</div>'
                    
                optional_html = ''
                if day.get("optional"):
                    optional_html += '<div style="margin-top: 1.25rem; margin-bottom: 0.65rem;"><span style="color: #d97706; font-weight: 800; font-size: 0.98rem; text-transform: uppercase; letter-spacing: 0.05em;">⏳ Optional Explorations</span></div>'
                    optional_html += '<div class="place-list-container">'
                    for p in day["optional"]:
                        name = p.get("name", "")
                        desc = p.get("description", "")
                        booking_url = p.get("booking_url", "")
                        
                        badges = []
                        if p.get("explore_time"):
                            badges.append(f'<span class="place-badge">⏱️ {p.get("explore_time")}</span>')
                        if p.get("distance"):
                            badges.append(f'<span class="place-badge">📍 {p.get("distance")}</span>')
                        badges_html = "".join(badges)
                        
                        cultural_match = re.search(r'(built in [^.]+?\.|ancient [^.]+?\.|dating to [^.]+?\.|associated with [^.]+?\.|historical significance:?[^.]+?\.|cultural significance:?[^.]+?\.)', desc, re.IGNORECASE)
                        cultural_html = ''
                        if cultural_match:
                            cultural_html = f'<div class="cultural-context-box"><strong>🏛️ Cultural & Historical Heritage:</strong> {cultural_match.group(0).strip()}</div>'
                            
                        booking_html = f'<div style="margin-top: 0.5rem;"><a href="{booking_url}" target="_blank" class="sunset-book-cta">🎟️ Book / Official Details &rarr;</a></div>' if booking_url else ''
                        
                        optional_html += (
                            f'<details class="sunset-place-details optional">'
                            f'<summary class="sunset-place-summary">'
                            f'<div class="place-summary-left">'
                            f'<span class="place-indicator-dot"></span>'
                            f'<span class="place-name-text">{name}</span>'
                            f'</div>'
                            f'<div class="place-summary-right">'
                            f'{badges_html}'
                            f'<span class="chevron-icon">▼</span>'
                            f'</div>'
                            f'</summary>'
                            f'<div class="sunset-place-body">'
                            f'<p class="place-description-text">{desc}</p>'
                            f'{cultural_html}'
                            f'{booking_html}'
                            f'</div>'
                            f'</details>'
                        )
                    optional_html += '</div>'
                    
                notes_html = ''
                if day.get("notes"):
                    notes_items = "".join([f'<div class="enrichment-item">🍃 {n}</div>' for n in day["notes"] if n])
                    if notes_items:
                        notes_html = (
                            f'<div class="enrichment-box">'
                            f'<div class="enrichment-title">✨ Local Culture & Dining Secrets:</div>'
                            f'{notes_items}'
                            f'</div>'
                        )
                    
                day_card_html = (
                    f'<div class="day-card">'
                    f'<div class="timeline-dot"></div>'
                    f'<div class="day-header">'
                    f'<span class="day-title-text">{day_title}</span>'
                    f'<span class="day-number-badge">DAY {day_num}</span>'
                    f'</div>'
                    f'{inter_city_html}'
                    f'{must_visit_html}'
                    f'{optional_html}'
                    f'{notes_html}'
                    f'</div>'
                )
                days_html_list.append(day_card_html)
                
            combined_timeline = f'<div class="timeline-wrapper">{"".join(days_html_list)}</div>'
            st.markdown(combined_timeline, unsafe_allow_html=True)
        else:
            format_itinerary_ui(st.session_state.plan)
            
    with tab_budget:
        structured_data = st.session_state.get("plan_structured")
        if structured_data and "cost_estimate" in structured_data:
            cost = structured_data["cost_estimate"]
            table_rows = ""
            for item in cost.get("items", []):
                cat = item.get("category", "")
                breakdown = item.get("breakdown", "")
                total = item.get("total", "")
                
                icon = "💸"
                if "accommodation" in cat.lower() or "hotel" in cat.lower():
                    icon = "🏨"
                elif "food" in cat.lower() or "dining" in cat.lower():
                    icon = "🍽️"
                elif "fuel" in cat.lower() or "gas" in cat.lower():
                    icon = "⛽"
                elif "transport" in cat.lower() or "cab" in cat.lower() or "car" in cat.lower() or "flight" in cat.lower() or "train" in cat.lower():
                    icon = "🚗"
                elif "ticket" in cat.lower() or "entry" in cat.lower():
                    icon = "🎟️"
                elif "miscellaneous" in cat.lower() or "shopping" in cat.lower() or "extra" in cat.lower():
                    icon = "🛍️"
                    
                table_rows += (
                    f'<tr style="border-bottom: 1px solid rgba(194,89,63,0.12);">'
                    f'<td style="padding: 13px 14px; font-weight: 700;">{icon} {cat}</td>'
                    f'<td style="padding: 13px 14px; opacity: 0.88; line-height: 1.45;">{breakdown}</td>'
                    f'<td style="padding: 13px 14px; font-weight: 800; text-align: right; color: #c2593f; font-size: 1.05rem;">{total}</td>'
                    f'</tr>'
                )
                
            st.markdown(
                f'<div class="budget-card">'
                f'<h3 class="budget-header-title">💰 Estimated Trip Cost Breakdown</h3>'
                f'<table class="budget-table">'
                f'<thead>'
                f'<tr>'
                f'<th>Category</th>'
                f'<th>Breakdown & Allocation</th>'
                f'<th style="text-align: right;">Total Amount</th>'
                f'</tr>'
                f'</thead>'
                f'<tbody>'
                f'{table_rows}'
                f'<tr class="budget-row-total">'
                f'<td colspan="2" style="padding: 16px 14px; border-radius: 0 0 0 14px; color: var(--text-color); font-weight: 800;">Total Estimated Investment (for 2 travelers)</td>'
                f'<td style="padding: 16px 14px; text-align: right; color: #c2593f; font-size: 1.25rem; font-weight: 900; border-radius: 0 0 14px 0;">{cost.get("total", "")}</td>'
                f'</tr>'
                f'</tbody>'
                f'</table>'
                f'</div>',
                unsafe_allow_html=True
            )
        else:
            st.info("Budget breakdown is not available.")
            
    with tab_export:
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            st.markdown("""
            <div class="day-card" style="text-align: center; padding: 2.25rem 2rem;">
                <div style="font-size: 3.2rem; margin-bottom: 0.75rem;">📄</div>
                <h4 style="font-family: 'Outfit', sans-serif; font-size: 1.35rem; margin-bottom: 0.5rem;">Export to Printable PDF</h4>
                <p style="opacity:0.75; font-size:0.92rem; margin-bottom: 1.5rem; line-height: 1.45;">Generate a beautifully formatted, publication-ready PDF itinerary with all day plans and maps.</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("📄 Generate PDF Document", key="btn_pdf_tab"):
                with st.spinner("Building PDF\u2026"):
                    structured_data = st.session_state.get("plan_structured")
                    st.session_state.pdf_bytes = generate_improved_pdf(
                        st.session_state.plan, st.session_state.stats,
                        structured_data=structured_data
                    )

            if "pdf_bytes" in st.session_state:
                st.download_button(
                    "📥 Download PDF Itinerary",
                    data=st.session_state.pdf_bytes,
                    file_name="Travel_Plan.pdf",
                    mime="application/pdf",
                    key="btn_pdf_download_tab"
                )

        with col_btn2:
            st.markdown("""
            <div class="day-card" style="text-align: center; padding: 2.25rem 2rem;">
                <div style="font-size: 3.2rem; margin-bottom: 0.75rem;">📅</div>
                <h4 style="font-family: 'Outfit', sans-serif; font-size: 1.35rem; margin-bottom: 0.5rem;">Sync to Calendar (.ics)</h4>
                <p style="opacity:0.75; font-size:0.92rem; margin-bottom: 1.5rem; line-height: 1.45;">Download standard iCalendar (.ics) events ready to import into Google Calendar, Apple Calendar, or Outlook.</p>
            </div>
            """, unsafe_allow_html=True)
            if st.button("📅 Generate Calendar Sync File", key="btn_ics_tab"):
                with st.spinner("Building Calendar\u2026"):
                    structured_data = st.session_state.get("plan_structured")
                    days_input = structured_data.get("days") if (structured_data and "days" in structured_data) else st.session_state.plan
                    st.session_state.ics_bytes = generate_ics_content(days_input)

            if "ics_bytes" in st.session_state:
                st.download_button(
                    "📥 Download Calendar (.ics)",
                    data=st.session_state.ics_bytes,
                    file_name="Travel_Itinerary.ics",
                    mime="text/calendar",
                    key="btn_ics_download_tab"
                )
