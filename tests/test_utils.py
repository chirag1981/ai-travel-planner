import pytest
from datetime import datetime
from utils import haversine_distance, generate_ics_content

def test_haversine_distance():
    # Distance between Surat (21.1702, 72.8311) and Mumbai (19.0760, 72.8777)
    # is roughly 233 km.
    dist = haversine_distance(21.1702, 72.8311, 19.0760, 72.8777)
    assert 230 <= dist <= 236

def test_generate_ics_content_structured():
    structured_days = [
        {
            "day": 1,
            "title": "Day 1: Arrival in Surat",
            "inter_city": "Drive from Airport (15 km)",
            "must_visit": [
                {"name": "Dumas Beach", "description": "Black sand beach", "explore_time": "1.5 hrs"}
            ],
            "optional": [
                {"name": "Surat Castle", "description": "Historical fort", "explore_time": "1 hr"}
            ],
            "notes": ["Try Locho at Jani Locho"]
        }
    ]
    
    start_date = datetime(2026, 7, 16)
    ics_bytes = generate_ics_content(structured_days, start_date)
    ics_text = ics_bytes.decode("utf-8")
    
    assert "BEGIN:VCALENDAR" in ics_text
    assert "BEGIN:VEVENT" in ics_text
    assert "SUMMARY:Day 1: Arrival in Surat" in ics_text
    # Check escaped characters and formatting
    assert "Dumas Beach (1.5 hrs): Black sand beach" in ics_text
    assert "Try Locho at Jani Locho" in ics_text
    assert "DTSTART;VALUE=DATE:20260716" in ics_text
    assert "DTEND;VALUE=DATE:20260717" in ics_text
    assert "END:VEVENT" in ics_text
    assert "END:VCALENDAR" in ics_text

def test_generate_ics_content_text():
    raw_text = """
    Day 1: Arrival in Surat
    We will reach Surat and go to hotel.
    - Must Visit:
      1. Dumas Beach (15 km) - Black sand beach
    - Optional:
      * Surat Castle (5 km) - Historical fort
    💡 Try Locho at Jani Locho.
    
    Day 2: Explore Surat
    Explore market.
    """
    
    start_date = datetime(2026, 7, 16)
    ics_bytes = generate_ics_content(raw_text, start_date)
    ics_text = ics_bytes.decode("utf-8")
    
    assert "BEGIN:VCALENDAR" in ics_text
    assert "SUMMARY:Day 1 Itinerary" in ics_text
    assert "SUMMARY:Day 2 Itinerary" in ics_text
    assert "DTSTART;VALUE=DATE:20260716" in ics_text
    assert "DTEND;VALUE=DATE:20260717" in ics_text
    assert "DTSTART;VALUE=DATE:20260717" in ics_text
    assert "DTEND;VALUE=DATE:20260718" in ics_text
    assert "END:VCALENDAR" in ics_text
