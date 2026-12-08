import logging
import os
import re
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

from agno.agent import Agent
from agno.models.deepseek import DeepSeek
from agno.models.google import Gemini
from agno.models.openai import OpenAIChat
from app.services.geo_service import (
    batch_geocode,
    get_distance_matrix,
    optimize_route,
)
from app.services.places_service import fetch_city_places
from app.services.search_service import get_serp_key, search_flight_prices, search_hotel_prices
from app.services.trip_store import (
    build_itinerary_cache_key,
    get_cached_itinerary,
    set_cached_itinerary,
)
from app.utils import normalize_uppercase
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ── Structured Pydantic Output Schemas ──

class Place(BaseModel):
    name: str = Field(description="Name of attraction or place")
    distance: Optional[str] = Field(None, description="Distance from central hub or previous stop, e.g. '5 km'")
    drive_time: Optional[str] = Field(None, description="Travel or driving time, e.g. '20 min'")
    explore_time: Optional[str] = Field(None, description="Recommended exploration time, e.g. '2 hours'")
    description: str = Field(description="Historical, cultural, or experiential description")
    booking_url: Optional[str] = Field(None, description="Official or booking link if known")
    lat: Optional[float] = Field(None, description="Latitude if known")
    lon: Optional[float] = Field(None, description="Longitude if known")


class DayPlan(BaseModel):
    day: int = Field(description="Day index starting at 1")
    title: str = Field(description="Title of the day, e.g. 'Day 1: Arrival & Coastal Highlights'")
    date_label: Optional[str] = Field(None, description="Formatted calendar date, e.g. 'Mon, Dec 14'")
    inter_city: Optional[str] = Field(None, description="Inter-city transit or route overview")
    must_visit: List[Place] = Field(default_factory=list, description="Curated highlights for the day")
    optional: List[Place] = Field(default_factory=list, description="Optional stops if time allows")
    dining: List[Place] = Field(default_factory=list, description="Best local restaurants, cafes, and street food spots")
    shopping: List[Place] = Field(default_factory=list, description="Best local bazaars, markets, and shopping areas")
    notes: List[str] = Field(default_factory=list, description="Local dining, food specialties, and cultural etiquette")


class PlannerOutput(BaseModel):
    days: List[DayPlan] = Field(description="Complete sequence of daily itineraries")


class CostItem(BaseModel):
    category: str = Field(description="Expense category: Accommodation, Food, Transit, Tickets, Misc")
    breakdown: str = Field(description="Formula or rate explanation")
    total: str = Field(description="Formatted cost amount")


class CostEstimate(BaseModel):
    items: List[CostItem] = Field(description="List of expense line items")
    total: str = Field(description="Grand estimated total for the trip")


class TripOutput(BaseModel):
    days: List[DayPlan] = Field(description="Complete sequence of daily itineraries")
    cost_estimate: CostEstimate = Field(description="Categorized trip budget estimate for 2 travelers")


# ── Model Factory ──

def get_model(provider: str):
    """Instantiate and return the requested Agno model or None."""
    provider = (provider or "gemini").lower()

    if "gemini" in provider or "google" in provider:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return None
        os.environ.setdefault("GOOGLE_API_KEY", api_key)
        os.environ.setdefault("GEMINI_API_KEY", api_key)
        model_id = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return Gemini(id=model_id, api_key=api_key)

    if "openai" in provider or "gpt" in provider:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            return None
        return OpenAIChat(id="gpt-4o-mini", api_key=api_key)

    if "deepseek" in provider:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            return None
        model_id = os.getenv("DEEPSEEK_MODEL_ID", "deepseek-chat")
        return DeepSeek(id=model_id, api_key=api_key)

    return None


CURRENCY_CONFIG = {
    "INR": {"symbol": "₹", "rate": 1.0},
    "USD": {"symbol": "$", "rate": 0.012},
    "EUR": {"symbol": "€", "rate": 0.011},
    "GBP": {"symbol": "£", "rate": 0.0095},
}


def _display_city(name: str) -> str:
    return name.strip().title() if name else ""


def _format_money(inr_amount: float, currency: str = "INR") -> str:
    cfg = CURRENCY_CONFIG.get((currency or "INR").upper(), CURRENCY_CONFIG["INR"])
    converted = max(1, round(inr_amount * cfg["rate"]))
    return f"{cfg['symbol']}{converted:,}"


def _compute_day_dates(start_date_str: Optional[str], days: int) -> List[Optional[str]]:
    if not start_date_str:
        return [None] * days
    try:
        base = datetime.strptime(str(start_date_str)[:10], "%Y-%m-%d").date()
        return [(base + timedelta(days=i)).strftime("%a, %b %d") for i in range(days)]
    except Exception:
        return [None] * days


def calculate_fallback_cost(
    days: int,
    budget_tier: str,
    transport_mode: str,
    total_distance_km: float = 0.0,
    travelers: int = 2,
    currency: str = "INR",
) -> CostEstimate:
    travelers = max(1, int(travelers or 2))
    currency = (currency or "INR").upper()
    budget_tier = (budget_tier or "MODERATE").upper()
    if budget_tier == "BACKPACKER":
        hotel_rate = 1200
        food_rate = 600
    elif budget_tier == "LUXURY":
        hotel_rate = 8500
        food_rate = 2800
    else:  # MODERATE
        hotel_rate = 3200
        food_rate = 1200

    rooms = max(1, (travelers + 1) // 2)
    items = [
        CostItem(
            category="Accommodation",
            breakdown=f"{_format_money(hotel_rate, currency)}/room/night x {rooms} room(s) x {days} nights",
            total=_format_money(hotel_rate * rooms * days, currency),
        ),
        CostItem(
            category="Food & Dining",
            breakdown=f"{_format_money(food_rate, currency)}/person/day x {travelers} traveler(s) x {days} days",
            total=_format_money(food_rate * travelers * days, currency),
        ),
    ]

    transport_mode = (transport_mode or "DRIVING").upper()
    if "DRIVING" in transport_mode:
        fuel_rate = max(1800, int(total_distance_km * 7.5)) if total_distance_km > 0 else days * 1200
        items.append(CostItem(category="Fuel & Highway Tolls", breakdown="Calculated route distance + local driving", total=_format_money(fuel_rate, currency)))
        items.append(CostItem(category="Local Parking & Transit", breakdown=f"{_format_money(400, currency)}/day x {days} days", total=_format_money(days * 400, currency)))
    elif "FLIGHT" in transport_mode:
        items.append(CostItem(category="Round-Trip Flights", breakdown=f"{travelers} traveler(s) x economy airfare", total=_format_money(7000 * travelers, currency)))
        items.append(CostItem(category="Airport Transfers & Cabs", breakdown=f"{_format_money(800, currency)}/day x {days} days", total=_format_money(days * 800, currency)))
    else:  # TRANSIT
        items.append(CostItem(category="Intercity Trains / Coaches", breakdown=f"{travelers} traveler(s) round trip", total=_format_money(2250 * travelers, currency)))
        items.append(CostItem(category="Local Metro & Autos", breakdown=f"{_format_money(500, currency)}/day x {days} days", total=_format_money(days * 500, currency)))

    items.append(CostItem(category="Sightseeing & Entry Passes", breakdown=f"Heritage passes x {travelers} traveler(s) x {days} days", total=_format_money(days * 350 * travelers, currency)))
    items.append(CostItem(category="Miscellaneous & Souvenirs", breakdown="Tips, emergency reserve, crafts", total=_format_money(days * 500, currency)))

    grand_total = 0
    for item in items:
        digits = re.findall(r"\d+", item.total.replace(",", ""))
        if digits:
            grand_total += int(digits[0])

    cfg = CURRENCY_CONFIG.get(currency, CURRENCY_CONFIG["INR"])
    return CostEstimate(
        items=items,
        total=f"{cfg['symbol']}{grand_total:,} (Est. for {travelers} traveler(s), {days} days, {budget_tier.title()})",
    )


def _to_place_list(items: List[Dict[str, Any]]) -> List[Place]:
    return [
        Place(
            name=item["name"],
            distance=item.get("distance"),
            drive_time=item.get("drive_time"),
            explore_time=item.get("explore_time"),
            description=item.get("description", ""),
            lat=item.get("lat"),
            lon=item.get("lon"),
        )
        for item in items
    ]


def generate_fallback_plan(
    origin: str,
    destination: str,
    stops: List[str],
    days: int,
    budget_tier: str,
    style: str,
    start_date: Optional[str] = None,
) -> PlannerOutput:
    """Deterministic travel itinerary generator backed by OpenStreetMap + Wikipedia (with generic fallback)."""
    all_dests = [destination] + [s for s in stops if s and s != destination]
    city_places_cache = {city: fetch_city_places(city) for city in set(all_dests)}
    city_day_counts: Dict[str, int] = {}
    day_dates = _compute_day_dates(start_date, days)
    origin_disp = _display_city(origin)
    daily_plans = []

    for d_idx in range(1, days + 1):
        target_city = all_dests[(d_idx - 1) % len(all_dests)]
        city_disp = _display_city(target_city)
        city_visit_idx = city_day_counts.get(target_city, 0)
        city_day_counts[target_city] = city_visit_idx + 1

        if d_idx == 1:
            title = f"Day 1: Departure from {origin_disp} & Arrival in {city_disp}" if origin_disp else f"Day 1: Arrival & Welcome in {city_disp}"
            inter_city = f"Depart from {origin_disp} to {city_disp}. Check into hotel and relax." if origin_disp else f"Check into hotel in {city_disp} and orient yourself."
        elif d_idx == days:
            title = f"Day {d_idx}: Final Explorations & Farewell from {city_disp}"
            inter_city = f"Conclude journey in {city_disp} and begin return journey."
        else:
            title = f"Day {d_idx}: Deep Dive into {city_disp}'s Heritage & Scenery"
            inter_city = f"Full day exploring key attractions and neighborhoods across {city_disp}."

        real_data = city_places_cache.get(target_city, {})
        attractions = real_data.get("attractions", [])
        dining_raw = real_data.get("dining", [])
        shopping_raw = real_data.get("shopping", [])

        # Slice 2-3 attractions per day without repeating when enough data exists
        start_a = city_visit_idx * 2
        day_attractions = attractions[start_a : start_a + 2]
        day_optional = attractions[start_a + 2 : start_a + 3]

        if day_attractions:
            must_visit = _to_place_list(day_attractions)
        else:
            must_visit = [
                Place(
                    name=f"{target_city} Historic Quarter & Landmark Sanctuary",
                    distance="3.5 km from center",
                    drive_time="15 min",
                    explore_time="2.5 hours",
                    description=f"Iconic historical monument offering architectural insight and cultural history of {target_city}.",
                ),
                Place(
                    name=f"{target_city} Scenic Promenade & Cultural Plaza",
                    distance="5 km from landmark",
                    drive_time="20 min",
                    explore_time="2 hours",
                    description="Bustling center for artisans, panoramic viewpoints, and authentic local street food delights.",
                ),
            ]

        if day_optional:
            optional = _to_place_list(day_optional)
        else:
            optional = [
                Place(
                    name=f"{target_city} Artisan Craft Bazaar",
                    distance="2 km from plaza",
                    drive_time="10 min",
                    explore_time="1.5 hours",
                    description="Traditional bazaar known for handmade textile weaving, spice trading, and local souvenirs.",
                )
            ]

        start_d = city_visit_idx * 2
        dining = _to_place_list(dining_raw[start_d : start_d + 2] or dining_raw[:2])

        start_s = city_visit_idx * 2
        shopping = _to_place_list(shopping_raw[start_s : start_s + 2] or shopping_raw[:2])

        notes = [
            f"Try local specialty cuisine and regional refreshments in {target_city}.",
            "Comfortable walking shoes are highly recommended for stone-paved lanes.",
            "Respect local cultural guidelines and dress conservatively at religious landmarks.",
        ]

        daily_plans.append(DayPlan(
            day=d_idx,
            title=title,
            date_label=day_dates[d_idx - 1],
            inter_city=inter_city,
            must_visit=must_visit,
            optional=optional,
            dining=dining,
            shopping=shopping,
            notes=notes,
        ))

    return PlannerOutput(days=daily_plans)


def structured_to_markdown(planner_output: PlannerOutput, cost_estimate: Optional[CostEstimate] = None) -> str:
    lines = []
    for day in planner_output.days:
        lines.append(f"### {day.title}\n")
        if day.inter_city:
            lines.append(f"> 🚗 **Transit Route**: {day.inter_city}\n")

        if day.must_visit:
            lines.append("#### ⭐ Must-Visit Highlights\n")
            for p in day.must_visit:
                meta = []
                if p.distance:
                    meta.append(f"📍 {p.distance}")
                if p.drive_time:
                    meta.append(f"⏱️ {p.drive_time}")
                if p.explore_time:
                    meta.append(f"⏳ {p.explore_time}")
                meta_str = f" *({', '.join(meta)})*" if meta else ""
                lines.append(f"- **{p.name}**{meta_str}: {p.description}")

        if day.optional:
            lines.append("\n#### ⏳ Optional If Time Permits\n")
            for p in day.optional:
                meta = []
                if p.distance:
                    meta.append(f"📍 {p.distance}")
                if p.explore_time:
                    meta.append(f"⏳ {p.explore_time}")
                meta_str = f" *({', '.join(meta)})*" if meta else ""
                lines.append(f"- **{p.name}**{meta_str}: {p.description}")

        if day.dining:
            lines.append("\n#### 🍽️ Best Places to Eat\n")
            for p in day.dining:
                meta_str = f" *(📍 {p.distance})*" if p.distance else ""
                lines.append(f"- **{p.name}**{meta_str}: {p.description}")

        if day.shopping:
            lines.append("\n#### 🛍️ Shopping & Local Bazaars\n")
            for p in day.shopping:
                meta_str = f" *(📍 {p.distance})*" if p.distance else ""
                lines.append(f"- **{p.name}**{meta_str}: {p.description}")

        if day.notes:
            lines.append("\n#### 💡 Local Tips & Food Insights\n")
            for note in day.notes:
                lines.append(f"- {note}")
        lines.append("\n---\n")

    if cost_estimate:
        lines.append(f"### 💰 Estimated Trip Budget: {cost_estimate.total}\n")
        lines.append("| Expense Category | Details | Estimated Cost |")
        lines.append("| :--- | :--- | :--- |")
        for item in cost_estimate.items:
            lines.append(f"| **{item.category}** | {item.breakdown} | `{item.total}` |")

    return "\n".join(lines)


def _summarize_ai_error(err: Exception) -> str:
    msg = str(err)
    lower = msg.lower()
    if "402" in lower or "resource_exhausted" in lower or "prepayment" in lower:
        return "AI provider quota/billing limit reached (HTTP 402). Showing OpenStreetMap & Wikipedia fallback itinerary."
    if "429" in lower or "rate limit" in lower:
        return "AI provider rate limit reached (HTTP 429). Showing OpenStreetMap & Wikipedia fallback itinerary."
    return "AI model was unavailable for this request. Showing OpenStreetMap & Wikipedia fallback itinerary."


def run_ai_itinerary_pipeline(
    origin: str,
    destination: str,
    stops: List[str],
    days: int,
    budget_tier: str,
    travel_style: str,
    transport_mode: str,
    model_choice: str = "gemini",
    custom_interests: str = "",
    start_date: Optional[str] = None,
    travelers: int = 2,
    currency: str = "INR",
) -> Dict[str, Any]:
    """
    Main orchestration pipeline that coordinates route optimization,
    SQLite itinerary caching, a single structured AI Agent call,
    and an OpenStreetMap/Wikipedia-backed fallback engine.
    """
    origin = normalize_uppercase(origin)
    destination = normalize_uppercase(destination)
    clean_stops = [normalize_uppercase(s) for s in stops if s and s.strip()]
    travelers = max(1, int(travelers or 2))
    currency = (currency or "INR").upper()
    start_date_str = str(start_date)[:10] if start_date else None

    cache_key = build_itinerary_cache_key({
        "origin": origin,
        "destination": destination,
        "stops": sorted(clean_stops),
        "days": days,
        "budget_tier": (budget_tier or "MODERATE").upper(),
        "travel_style": (travel_style or "BALANCED").upper(),
        "transport_mode": (transport_mode or "DRIVING").upper(),
        "model_choice": (model_choice or "gemini").lower(),
        "custom_interests": (custom_interests or "").strip().lower(),
        "start_date": start_date_str,
        "travelers": travelers,
        "currency": currency,
    })
    cached = get_cached_itinerary(cache_key)
    if cached:
        logger.info("Serving cached itinerary for %s -> %s", origin or "LOCAL", destination)
        return cached

    # 1. Optimize Route
    all_dests = [destination] + [s for s in clean_stops if s != destination]
    start_point = origin or destination
    optimized_dests, _ = optimize_route(start_point, all_dests)
    dest_str = " -> ".join(_display_city(c) for c in optimized_dests)

    # 2. Distance Matrix & City Coordinates for Map
    route_points = ([origin] if origin else []) + optimized_dests
    total_dist_km = get_distance_matrix(route_points)
    geo_map, _, _ = batch_geocode(route_points)
    city_coords = [
        {"name": _display_city(pt), "lat": geo_map[pt][1], "lon": geo_map[pt][0]}
        for pt in route_points
        if pt in geo_map
    ]

    # 3. Optional SerpAPI Pre-fetch (only when key is set)
    live_pricing_context = []
    if get_serp_key():
        base_dt = date.today() + timedelta(days=14)
        if start_date_str:
            try:
                base_dt = datetime.strptime(start_date_str, "%Y-%m-%d").date()
            except Exception:
                pass
        check_in = base_dt.isoformat()
        check_out = (base_dt + timedelta(days=days)).isoformat()
        live_pricing_context.append(search_hotel_prices(destination, check_in, check_out))
        if "FLIGHT" in (transport_mode or "").upper() and origin:
            live_pricing_context.append(search_flight_prices(origin, destination, check_in, check_out))

    # 4. Single-Agent AI Generation
    model = get_model(model_choice)
    structured_plan: Optional[PlannerOutput] = None
    cost_estimate: Optional[CostEstimate] = None
    ai_warning: Optional[str] = None
    cfg = CURRENCY_CONFIG.get(currency, CURRENCY_CONFIG["INR"])

    if model is not None:
        try:
            pricing_block = "\n".join(live_pricing_context) if live_pricing_context else f"No live SerpAPI pricing; use realistic {currency} ({cfg['symbol']}) estimates."
            planner_agent = Agent(
                name="Travel Architect",
                model=model,
                output_schema=TripOutput,
                structured_outputs=True,
                description="Expert travel architect creating detailed day-by-day itineraries with dining, shopping, and budget.",
                instructions=[
                    f"Plan a {days}-day trip for {travelers} traveler(s). Budget: {budget_tier}. Style: {travel_style}. Transport: {transport_mode}. Currency: {currency} ({cfg['symbol']}).",
                    f"Origin city: {_display_city(origin) or 'Local'}. Destination sequence: {dest_str}. Total route distance: ~{total_dist_km} km.",
                    "Use clean Title Case for city names and headings (e.g. Udaipur, not UDAIPUR).",
                    "CRITICAL: Do NOT plan sightseeing in the origin city itself; Day 1 covers travel to the first destination.",
                    "For EACH day include:",
                    "1. must_visit: 2-3 specific, real landmarks/attractions with realistic distance, drive_time, explore_time, and description.",
                    "2. optional: 1-2 nearby optional stops.",
                    "3. dining: 2 specific, real local restaurants, cafes, or street-food spots with signature dishes.",
                    "4. shopping: 1-2 specific, real local bazaars, markets, or craft hubs and what to buy there.",
                    "5. notes: practical cultural tips, best time to visit, and local transport advice.",
                    f"Custom traveler interests: {custom_interests or 'None specified'}.",
                    f"Calculate cost_estimate in {currency} ({cfg['symbol']}) for {travelers} traveler(s) across Accommodation, Food, Transportation, Entry Tickets, and Miscellaneous.\n{pricing_block}",
                ],
                add_datetime_to_context=True,
            )

            logger.info(f"Running single-agent planner with model: {model_choice}")
            res = planner_agent.run(
                f"Create a complete {days}-day itinerary and budget in {currency} for {travelers} traveler(s) visiting {dest_str} starting from {_display_city(origin) or _display_city(destination)}."
            )
            content = getattr(res, "content", None)
            if isinstance(content, TripOutput):
                structured_plan = PlannerOutput(days=content.days)
                cost_estimate = content.cost_estimate
            elif isinstance(content, PlannerOutput):
                structured_plan = content
            else:
                ai_warning = _summarize_ai_error(Exception(str(content or "")))
                if ai_warning.startswith("AI model was unavailable") and content:
                    ai_warning = "AI response could not be parsed cleanly. Showing OpenStreetMap & Wikipedia fallback itinerary."
        except Exception as e:
            logger.warning(f"AI execution error: {e}. Falling back to OSM/Wikipedia plan engine.")
            ai_warning = _summarize_ai_error(e)
    else:
        ai_warning = f"No API key configured for '{model_choice}'. Showing OpenStreetMap & Wikipedia fallback itinerary."

    # 5. Fallback if AI produced no structured plan
    if structured_plan is None:
        structured_plan = generate_fallback_plan(
            origin=origin,
            destination=destination,
            stops=optimized_dests,
            days=days,
            budget_tier=budget_tier,
            style=travel_style,
            start_date=start_date_str,
        )
    else:
        day_dates = _compute_day_dates(start_date_str, len(structured_plan.days))
        for idx, d in enumerate(structured_plan.days):
            if not d.date_label and idx < len(day_dates):
                d.date_label = day_dates[idx]

    if cost_estimate is None:
        cost_estimate = calculate_fallback_cost(
            days=days,
            budget_tier=budget_tier,
            transport_mode=transport_mode,
            total_distance_km=total_dist_km,
            travelers=travelers,
            currency=currency,
        )

    markdown_text = structured_to_markdown(structured_plan, cost_estimate)

    result = {
        "origin": origin,
        "destination": destination,
        "origin_display": _display_city(origin),
        "destination_display": _display_city(destination),
        "optimized_destinations": optimized_dests,
        "route_str": dest_str,
        "city_coords": city_coords,
        "total_distance_km": total_dist_km,
        "duration_days": days,
        "start_date": start_date_str,
        "travelers": travelers,
        "currency": currency,
        "budget_tier": budget_tier,
        "travel_style": travel_style,
        "transport_mode": transport_mode,
        "structured_plan": structured_plan.model_dump(),
        "cost_estimate": cost_estimate.model_dump(),
        "markdown": markdown_text,
        "ai_warning": ai_warning,
    }
    ttl = 21600 if ai_warning else 86400
    set_cached_itinerary(cache_key, result, ttl_seconds=ttl)
    return result
