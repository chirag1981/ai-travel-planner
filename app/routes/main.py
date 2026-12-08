import logging
from flask import Blueprint, flash, redirect, render_template, request, session, url_for
from app.forms import TripPlannerForm
from app.services.ai_planner import run_ai_itinerary_pipeline
from app.services.trip_store import get_trip, list_recent_trips, save_trip

logger = logging.getLogger(__name__)

main_bp = Blueprint("main", __name__)


def get_active_trip(trip_id: str = None):
    """Resolve trip from explicit ID, SQLite session reference, or legacy session dict."""
    if trip_id:
        trip = get_trip(trip_id)
        if trip:
            return trip
    sess_id = session.get("current_trip_id")
    if sess_id:
        trip = get_trip(sess_id)
        if trip:
            return trip
    return session.get("current_trip")


@main_bp.route("/", methods=["GET", "POST"])
def index():
    form = TripPlannerForm()

    if form.validate_on_submit():
        form.normalize_fields()

        origin = form.origin.data or ""
        destination = form.destination.data
        stops = [s.strip() for s in (form.stops.data or "").split(",") if s.strip()]
        duration = form.duration.data
        start_date = form.start_date.data.isoformat() if form.start_date.data else None
        travelers = form.travelers.data or 2
        currency = form.currency.data or "INR"
        budget_tier = form.budget_tier.data
        travel_style = form.travel_style.data
        transport_mode = form.transport_mode.data
        model_provider = form.model_provider.data
        custom_interests = form.custom_interests.data or ""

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
            flash(f"Itinerary for {destination.title()} successfully generated!", "success")
            return redirect(url_for("main.itinerary_by_id", trip_id=trip_id))
        except Exception as e:
            logger.exception("Error generating itinerary")
            flash(f"Could not generate itinerary: {str(e)}", "danger")

    recent_trips = list_recent_trips(limit=5)
    return render_template("index.html", form=form, recent_trips=recent_trips)


@main_bp.route("/itinerary", methods=["GET"])
def itinerary():
    trip = get_active_trip()
    if not trip:
        flash("No active itinerary found. Create a new trip plan below!", "info")
        return redirect(url_for("main.index"))

    return render_template("itinerary.html", trip=trip)


@main_bp.route("/itinerary/<trip_id>", methods=["GET"])
def itinerary_by_id(trip_id: str):
    trip = get_trip(trip_id)
    if not trip:
        flash("That itinerary was not found. Create a new trip plan below!", "warning")
        return redirect(url_for("main.index"))
    session["current_trip_id"] = trip_id
    return render_template("itinerary.html", trip=trip)


@main_bp.route("/about", methods=["GET"])
def about():
    return render_template("about.html")
