from app.utils import normalize_uppercase, sanitize_csv_cell, haversine_distance, generate_ics_content
from app.services.export_service import generate_pdf_itinerary


def test_homepage_loads(client):
    """Verify landing page loads with status code 200 and Warm Sunset theme."""
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"AI Travel Agent" in resp.data
    assert b"Configure Your Journey" in resp.data
    assert b"tripPlannerForm" in resp.data
    assert b"Primary Destination" in resp.data


def test_about_page_loads(client):
    """Verify about page with multi-agent architecture loads."""
    resp = client.get("/about")
    assert resp.status_code == 200
    assert b"Multi-Agent System Architecture" in resp.data


def test_itinerary_redirects_when_no_session(client):
    """Accessing /itinerary without active session should flash message and redirect to /."""
    resp = client.get("/itinerary", follow_redirects=True)
    assert resp.status_code == 200
    assert b"No active itinerary found" in resp.data


def test_itinerary_renders_with_session_trip(client):
    """Verify /itinerary renders properly when session holds a generated trip."""
    with client.session_transaction() as sess:
        sess["current_trip"] = {
            "destination": "GOA",
            "origin": "MUMBAI",
            "duration_days": 4,
            "route_str": "MUMBAI -> GOA",
            "total_distance_km": 580.0,
            "budget_tier": "MODERATE",
            "travel_style": "BALANCED",
            "transport_mode": "DRIVING",
            "structured_plan": {
                "days": [
                    {
                        "day": 1,
                        "title": "Day 1: Coastal Drive & Arrival",
                        "inter_city": "Drive from Mumbai to Goa",
                        "must_visit": [
                            {"name": "Calangute Beach", "distance": "5 km", "description": "Lively beach"}
                        ],
                        "optional": [],
                        "notes": ["Try local seafood curry"],
                    }
                ]
            },
            "cost_estimate": {
                "items": [
                    {"category": "Accommodation", "breakdown": "4 nights", "total": "₹12,800"}
                ],
                "total": "₹28,500",
            },
        }

    resp = client.get("/itinerary")
    assert resp.status_code == 200
    assert b"GOA" in resp.data
    assert b"Daily Itinerary Timeline" in resp.data
    assert b"Calangute Beach" in resp.data
    assert b"Download PDF" in resp.data
    assert b"Accommodation" in resp.data
    assert b"12,800" in resp.data


def test_uppercase_normalization_utility():
    """Verify uppercase normalization rule per Flask standards."""
    assert normalize_uppercase("mumbai") == "MUMBAI"
    assert normalize_uppercase("  new york ") == "NEW YORK"
    assert normalize_uppercase("") == ""
    assert normalize_uppercase(None) == ""


def test_csv_injection_guard():
    """Verify leading =, +, -, @ characters are sanitized."""
    assert sanitize_csv_cell("=SUM(A1:A10)") == "'=SUM(A1:A10)"
    assert sanitize_csv_cell("+44123456") == "'+44123456"
    assert sanitize_csv_cell("-150") == "'-150"
    assert sanitize_csv_cell("@admin") == "'@admin"
    assert sanitize_csv_cell("Normal text") == "Normal text"


def test_haversine_distance():
    """Verify haversine distance calculation between known coordinates (e.g. Mumbai to Pune ~120km)."""
    # Mumbai: 18.9220, 72.8347; Pune: 18.5204, 73.8567
    dist = haversine_distance(18.9220, 72.8347, 18.5204, 73.8567)
    assert 100 < dist < 150


def test_api_distance_lookup(client):
    """Test the fast distance lookup endpoint."""
    resp = client.post("/api/lookup-distance", json={"city_a": "MUMBAI", "city_b": "PUNE"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"] is True
    assert "km" in data["result"]


def test_api_distance_lookup_missing_input(client):
    """Test validation failure on distance lookup."""
    resp = client.post("/api/lookup-distance", json={"city_a": ""})
    assert resp.status_code == 400
    data = resp.get_json()
    assert data["success"] is False


def test_api_optimize_route(client):
    """Test TSP route optimizer endpoint."""
    resp = client.post("/api/optimize-route", json={
        "origin": "DELHI",
        "stops": ["AGRA", "JAIPUR"],
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"] is True
    assert len(data["optimized_stops"]) == 2


def test_pdf_and_ics_generation():
    """Verify that ReportLab PDF and ICS files are generated with non-empty bytes."""
    sample_trip = {
        "destination": "GOA",
        "origin": "MUMBAI",
        "duration_days": 3,
        "route_str": "MUMBAI -> GOA",
        "total_distance_km": 580.5,
        "budget_tier": "MODERATE",
        "travel_style": "BALANCED",
        "transport_mode": "DRIVING",
        "structured_plan": {
            "days": [
                {
                    "day": 1,
                    "title": "Day 1: Arrival in Goa",
                    "inter_city": "Drive from Mumbai to Goa",
                    "must_visit": [
                        {"name": "Calangute Beach", "distance": "5 km", "description": "Lively coastal haven"}
                    ],
                    "optional": [],
                    "notes": ["Sample authentic seafood curry"],
                }
            ]
        },
        "cost_estimate": {
            "items": [
                {"category": "Accommodation", "breakdown": "3 nights", "total": "₹9,600"}
            ],
            "total": "₹22,000",
        },
    }

    pdf_bytes = generate_pdf_itinerary(sample_trip)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF")

    ics_bytes = generate_ics_content(sample_trip["structured_plan"]["days"])
    assert isinstance(ics_bytes, bytes)
    assert b"BEGIN:VCALENDAR" in ics_bytes
    assert b"END:VCALENDAR" in ics_bytes


def test_custom_404(client):
    """Verify custom 404 page renders gracefully."""
    resp = client.get("/non-existent-page")
    assert resp.status_code == 404
    assert b"Off the Beaten Path" in resp.data


def test_sqlite_trip_store_and_share_route(client, tmp_path, monkeypatch):
    """Verify trips persist to SQLite and render via /itinerary/<trip_id> with dining & shopping."""
    from app.services.trip_store import save_trip, get_trip, list_recent_trips

    monkeypatch.setenv("TRIP_DB_PATH", str(tmp_path / "test_trips.db"))

    trip_payload = {
        "destination": "UDAIPUR",
        "destination_display": "Udaipur",
        "origin": "SURAT",
        "origin_display": "Surat",
        "duration_days": 2,
        "travelers": 3,
        "currency": "USD",
        "route_str": "Udaipur",
        "total_distance_km": 480.0,
        "budget_tier": "MODERATE",
        "travel_style": "BALANCED",
        "transport_mode": "DRIVING",
        "structured_plan": {
            "days": [
                {
                    "day": 1,
                    "title": "Day 1: Arrival in Udaipur",
                    "date_label": "Mon, Dec 14",
                    "must_visit": [{"name": "City Palace", "distance": "1 km", "description": "Royal palace"}],
                    "optional": [],
                    "dining": [{"name": "Ambrai", "distance": "1.2 km", "description": "Lakeside dining"}],
                    "shopping": [{"name": "Hathi Pol Bazaar", "distance": "1.5 km", "description": "Crafts & textiles"}],
                    "notes": ["Try Dal Baati Churma"],
                }
            ]
        },
        "cost_estimate": {
            "items": [{"category": "Accommodation", "breakdown": "2 nights", "total": "$150"}],
            "total": "$320",
        },
    }

    trip_id = save_trip(trip_payload)
    assert get_trip(trip_id)["destination"] == "UDAIPUR"
    assert len(list_recent_trips(limit=5)) == 1

    resp = client.get(f"/itinerary/{trip_id}")
    assert resp.status_code == 200
    assert b"Udaipur" in resp.data
    assert b"Ambrai" in resp.data
    assert b"Hathi Pol Bazaar" in resp.data
    assert b"Mon, Dec 14" in resp.data


def test_multi_currency_fallback_cost():
    """Verify fallback cost scales by travelers and converts currency."""
    from app.services.ai_planner import calculate_fallback_cost

    cost_usd = calculate_fallback_cost(days=3, budget_tier="MODERATE", transport_mode="DRIVING", travelers=4, currency="USD")
    assert "$" in cost_usd.total
    assert "4 traveler(s)" in cost_usd.total
