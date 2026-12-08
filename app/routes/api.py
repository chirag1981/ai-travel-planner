import logging
from flask import Blueprint, jsonify, request, session
from app.extensions import limiter
from app.services.ai_planner import run_ai_itinerary_pipeline
from app.services.geo_service import lookup_driving_distance, optimize_route
from app.services.trip_store import save_trip
from app.utils import normalize_uppercase

logger = logging.getLogger(__name__)

api_bp = Blueprint("api", __name__, url_prefix="/api")


@api_bp.route("/generate-plan", methods=["POST"])
@limiter.limit("15 per minute")
def api_generate_plan():
    data = request.get_json(silent=True) or request.form.to_dict()

    destination = normalize_uppercase(data.get("destination", ""))
    if not destination:
        return jsonify({"success": False, "error": "Primary destination is required."}), 400

    origin = normalize_uppercase(data.get("origin", ""))
    raw_stops = data.get("stops", "")
    if isinstance(raw_stops, list):
        stops = [normalize_uppercase(s) for s in raw_stops if s]
    else:
        stops = [normalize_uppercase(s) for s in str(raw_stops).split(",") if s.strip()]

    try:
        duration = int(data.get("duration", 3))
        duration = max(1, min(30, duration))
    except (ValueError, TypeError):
        duration = 3

    budget_tier = normalize_uppercase(data.get("budget_tier", "MODERATE"))
    travel_style = normalize_uppercase(data.get("travel_style", "BALANCED"))
    transport_mode = normalize_uppercase(data.get("transport_mode", "DRIVING"))
    model_provider = data.get("model_provider", "gemini").lower()
    custom_interests = data.get("custom_interests", "")[:500]
    start_date = data.get("start_date") or None
    currency = normalize_uppercase(data.get("currency", "INR")) or "INR"
    try:
        travelers = max(1, min(20, int(data.get("travelers", 2))))
    except (ValueError, TypeError):
        travelers = 2

    try:
        trip_data = run_ai_itinerary_pipeline(
            origin=origin,
            destination=destination,
            stops=stops,
            days=duration,
            budget_tier=budget_tier,
            travel_style=travel_style,
            transport_mode=transport_mode,
            model_choice=model_provider,
            custom_interests=custom_interests,
            start_date=start_date,
            travelers=travelers,
            currency=currency,
        )
        trip_id = save_trip(trip_data)
        session["current_trip_id"] = trip_id
        session.pop("current_trip", None)
        return jsonify({"success": True, "trip_id": trip_id, "redirect_url": f"/itinerary/{trip_id}", "data": trip_data})
    except Exception as e:
        logger.exception("API generation failure")
        return jsonify({"success": False, "error": str(e)}), 500


@api_bp.route("/optimize-route", methods=["POST"])
@limiter.limit("30 per minute")
def api_optimize_route():
    data = request.get_json(silent=True) or request.form.to_dict()
    start_point = normalize_uppercase(data.get("origin") or data.get("destination", ""))
    raw_stops = data.get("stops", [])

    if isinstance(raw_stops, str):
        stops = [s.strip() for s in raw_stops.split(",") if s.strip()]
    elif isinstance(raw_stops, list):
        stops = raw_stops
    else:
        stops = []

    if not start_point and not stops:
        return jsonify({"success": False, "error": "No destinations provided for optimization."}), 400

    ordered, warnings = optimize_route(start_point, stops)
    return jsonify({
        "success": True,
        "start_point": start_point,
        "optimized_stops": ordered,
        "warnings": warnings,
    })


@api_bp.route("/lookup-distance", methods=["POST"])
@limiter.limit("60 per minute")
def api_lookup_distance():
    data = request.get_json(silent=True) or request.form.to_dict()
    city_a = normalize_uppercase(data.get("city_a", ""))
    city_b = normalize_uppercase(data.get("city_b", ""))

    if not city_a or not city_b:
        return jsonify({"success": False, "error": "Both city_a and city_b are required."}), 400

    result = lookup_driving_distance(city_a, city_b)
    return jsonify({"success": True, "city_a": city_a, "city_b": city_b, "result": result})
