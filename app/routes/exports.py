import logging
from datetime import datetime
from flask import Blueprint, Response, abort, flash, redirect, request, session, url_for
from app.routes.main import get_active_trip
from app.services.export_service import generate_ics_calendar, generate_pdf_itinerary
from app.utils import normalize_uppercase

logger = logging.getLogger(__name__)

exports_bp = Blueprint("exports", __name__, url_prefix="/export")


@exports_bp.route("/pdf", methods=["GET", "POST"])
def export_pdf():
    trip = get_active_trip(request.args.get("trip_id"))
    if not trip:
        flash("No active itinerary to export as PDF.", "warning")
        return redirect(url_for("main.index"))

    try:
        pdf_bytes = generate_pdf_itinerary(trip)
        destination = normalize_uppercase(trip.get("destination", "TRIP")).replace(" ", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        filename = f"Itinerary_{destination}_{timestamp}.pdf"

        return Response(
            pdf_bytes,
            mimetype="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as e:
        logger.exception("Error producing PDF export")
        flash(f"Failed to generate PDF: {e}", "danger")
        return redirect(url_for("main.itinerary"))


@exports_bp.route("/ics", methods=["GET", "POST"])
def export_ics():
    trip = get_active_trip(request.args.get("trip_id"))
    if not trip:
        flash("No active itinerary to export to calendar.", "warning")
        return redirect(url_for("main.index"))

    try:
        ics_bytes = generate_ics_calendar(trip)
        destination = normalize_uppercase(trip.get("destination", "TRIP")).replace(" ", "_")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        filename = f"Trip_{destination}_{timestamp}.ics"

        return Response(
            ics_bytes,
            mimetype="text/calendar; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )
    except Exception as e:
        logger.exception("Error producing ICS export")
        flash(f"Failed to generate calendar file: {e}", "danger")
        return redirect(url_for("main.itinerary"))
