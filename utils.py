import math
import re
import uuid
from datetime import datetime, timedelta

def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance between two points on the Earth in kilometers."""
    r = 6371.0  # Earth's radius in kilometers
    lat1_rad, lon1_rad, lat2_rad, lon2_rad = map(math.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad
    a = math.sin(dlat / 2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2)**2
    c = 2 * math.asin(math.sqrt(a))
    return r * c

def generate_ics_content(days_input, start_date=None) -> bytes:
    """
    Generate an ICS calendar file content from structured days or raw text.
    
    Args:
        days_input: List of dicts (structured day data) or a raw markdown string.
        start_date: Optional start datetime (defaults to today).
        
    Returns:
        bytes: ICS file content.
    """
    if start_date is None:
        start_date = datetime.today()
        
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//AI Travel Planner//github.com//",
        "CALSCALE:GREGORIAN",
        "METHOD:PUBLISH"
    ]
    
    dtstamp = datetime.now().strftime("%Y%m%dT%H%M%SZ")
    
    # Parse input into a common structured format: list of dicts
    structured_days = []
    
    if isinstance(days_input, str):
        # Fallback regex parsing of raw text
        day_pattern = re.compile(r'Day\s*(\d+)\b[:\s\-]+(.*?)(?=Day\s*\d+\b|$)', re.IGNORECASE | re.DOTALL)
        days_found = day_pattern.findall(days_input)
        
        if not days_found:
            # Single event with everything
            structured_days.append({
                "day_num": 1,
                "title": "Travel Itinerary",
                "description": days_input.strip()
            })
        else:
            for day_num_str, day_content in days_found:
                try:
                    day_num = int(day_num_str)
                except ValueError:
                    day_num = len(structured_days) + 1
                structured_days.append({
                    "day_num": day_num,
                    "title": f"Day {day_num} Itinerary",
                    "description": day_content.strip()
                })
    elif isinstance(days_input, list):
        for i, day in enumerate(days_input):
            day_num = day.get("day", i + 1)
            title = day.get("title", f"Day {day_num} Itinerary")
            
            # Format description from structured fields
            desc_parts = []
            
            inter_city = day.get("inter_city")
            if inter_city:
                desc_parts.append(f"🚗 Travel: {inter_city}")
                
            must_visit = day.get("must_visit", [])
            if must_visit:
                desc_parts.append("\n⭐ Must Visit:")
                for p in must_visit:
                    name = p.get("name") if isinstance(p, dict) else getattr(p, "name", "")
                    desc = p.get("description") if isinstance(p, dict) else getattr(p, "description", "")
                    ex_time = p.get("explore_time") if isinstance(p, dict) else getattr(p, "explore_time", "")
                    time_str = f" ({ex_time})" if ex_time else ""
                    desc_parts.append(f"- {name}{time_str}: {desc}")
                    
            optional = day.get("optional", [])
            if optional:
                desc_parts.append("\n⏳ Optional (If time permits):")
                for p in optional:
                    name = p.get("name") if isinstance(p, dict) else getattr(p, "name", "")
                    desc = p.get("description") if isinstance(p, dict) else getattr(p, "description", "")
                    ex_time = p.get("explore_time") if isinstance(p, dict) else getattr(p, "explore_time", "")
                    time_str = f" ({ex_time})" if ex_time else ""
                    desc_parts.append(f"- {name}{time_str}: {desc}")
                    
            notes = day.get("notes", [])
            if notes:
                desc_parts.append("\n💡 Enrichment Notes:")
                for note in notes:
                    desc_parts.append(f"- {note}")
                    
            structured_days.append({
                "day_num": day_num,
                "title": title,
                "description": "\n".join(desc_parts).strip()
            })
            
    # Write events to lines
    for day in structured_days:
        day_num = day["day_num"]
        current_date = start_date + timedelta(days=day_num - 1)
        start_str = current_date.strftime("%Y%m%d")
        # Exclusive end date: +1 day makes it a full-day event spanning exactly 1 day
        end_str = (current_date + timedelta(days=1)).strftime("%Y%m%d")
        
        summary = day["title"]
        description = day["description"]
        
        # Escape characters according to RFC 5545
        escaped_desc = (description
                        .replace("\\", "\\\\")
                        .replace("\n", "\\n")
                        .replace(",", "\\,")
                        .replace(";", "\\;"))
        escaped_summary = (summary
                           .replace("\\", "\\\\")
                           .replace(",", "\\,")
                           .replace(";", "\\;"))
        
        uid = f"{uuid.uuid4()}@aitravelplanner"
        
        lines.extend([
            "BEGIN:VEVENT",
            f"UID:{uid}",
            f"DTSTAMP:{dtstamp}",
            f"DTSTART;VALUE=DATE:{start_str}",
            f"DTEND;VALUE=DATE:{end_str}",
            f"SUMMARY:{escaped_summary}",
            f"DESCRIPTION:{escaped_desc}",
            "END:VEVENT"
        ])
        
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines).encode("utf-8")
