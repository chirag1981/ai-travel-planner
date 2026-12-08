import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


def get_serp_key() -> str:
    return os.environ.get("SERP_API_KEY") or os.environ.get("SERPAPI_API_KEY") or ""


def search_hotel_prices(destination: str, check_in_date: str, check_out_date: str) -> str:
    """
    Search current hotel prices for a destination using Google Hotels via SerpAPI.
    """
    serp_key = get_serp_key()
    if not serp_key:
        return "SerpAPI key not configured. Using standard regional accommodation rates."

    try:
        import serpapi

        params = {
            "engine": "google_hotels",
            "q": destination,
            "check_in_date": check_in_date,
            "check_out_date": check_out_date,
            "currency": "INR",
            "gl": "in",
            "hl": "en",
            "api_key": serp_key,
        }
        search = serpapi.GoogleSearch(params)
        results = search.get_dict()
        properties = results.get("properties", [])
        if not properties:
            return f"No live hotel listings returned for {destination}."

        summaries = []
        for prop in properties[:6]:
            name = prop.get("name", "Unknown Hotel")
            price = prop.get("rate_per_night", {}).get(
                "lowest", prop.get("total_rate", {}).get("extracted_lowest", "N/A")
            )
            rating = prop.get("rating", prop.get("overall_rating", "N/A"))
            prop_type = prop.get("type", "Hotel")
            if isinstance(price, dict):
                price = price.get("extracted_lowest", str(price))
            summaries.append(f"- {name} ({prop_type}): ~₹{price}/night, rating: {rating}/5")

        return f"Current Hotel Rates in {destination} ({check_in_date} to {check_out_date}):\n" + "\n".join(summaries)
    except Exception as e:
        logger.warning(f"Hotel search failed for {destination}: {e}")
        return f"Live hotel rates unavailable: {e}"


def search_flight_prices(origin: str, destination: str, date: str, return_date: str = "") -> str:
    """
    Search current flight prices between two cities using Google Flights via SerpAPI.
    """
    serp_key = get_serp_key()
    if not serp_key:
        return "SerpAPI key not configured. Using estimated standard airfares."

    try:
        import serpapi

        params = {
            "engine": "google_flights",
            "departure_id": origin,
            "arrival_id": destination,
            "outbound_date": date,
            "currency": "INR",
            "gl": "in",
            "hl": "en",
            "api_key": serp_key,
        }
        if return_date:
            params["return_date"] = return_date
            params["type"] = "1"
        else:
            params["type"] = "2"

        search = serpapi.GoogleSearch(params)
        results = search.get_dict()
        best_flights = results.get("best_flights", [])
        other_flights = results.get("other_flights", [])
        all_flights = (best_flights + other_flights)[:6]

        if not all_flights:
            return f"No direct flight listings found for route {origin} -> {destination} on {date}."

        summaries = []
        for flight in all_flights:
            price = flight.get("price", "N/A")
            duration = flight.get("total_duration", "N/A")
            legs = flight.get("flights", [])
            airline = legs[0].get("airline", "Airline") if legs else "Airline"
            departure = legs[0].get("departure_airport", {}).get("time", "") if legs else ""
            arrival = legs[-1].get("arrival_airport", {}).get("time", "") if legs else ""
            stops = len(legs) - 1
            stop_text = "Non-stop" if stops == 0 else f"{stops} stop(s)"
            summaries.append(f"- {airline}: ₹{price} | {stop_text} | {departure}→{arrival} ({duration} min)")

        return f"Flight options from {origin} to {destination} ({date}):\n" + "\n".join(summaries)
    except Exception as e:
        logger.warning(f"Flight search failed for {origin}->{destination}: {e}")
        return f"Live flight rates unavailable: {e}"
