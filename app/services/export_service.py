import re
from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional

from app.utils import generate_ics_content, normalize_uppercase
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# ── Warm Sunset / Earthy Editorial PDF Palette ──
C_PRIMARY = HexColor("#EA580C")  # Sunset Terracotta
C_ACCENT = HexColor("#F59E0B")   # Warm Amber
C_DARK = HexColor("#1E1916")     # Warm Espresso
C_MUTED = HexColor("#6B5C53")    # Earthy Grey
C_LIGHT_BG = HexColor("#FAF6F0") # Warm Sand Cream
C_BORDER = HexColor("#E2D7CC")   # Soft Sand Border
C_GREEN = HexColor("#059669")    # Muted Emerald


def _escape(text: str) -> str:
    if not text:
        return ""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _build_pdf_styles():
    return {
        "title": ParagraphStyle(
            "DocTitle",
            fontSize=24,
            leading=28,
            textColor=C_PRIMARY,
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "DocSubtitle",
            fontSize=12,
            leading=16,
            textColor=C_MUTED,
            alignment=TA_CENTER,
            fontName="Helvetica",
            spaceAfter=16,
        ),
        "summary_label": ParagraphStyle(
            "SummaryLabel",
            fontSize=8,
            leading=11,
            textColor=C_MUTED,
            fontName="Helvetica-Bold",
            spaceAfter=1,
        ),
        "summary_value": ParagraphStyle(
            "SummaryValue",
            fontSize=11,
            leading=14,
            textColor=C_DARK,
            fontName="Helvetica-Bold",
            spaceAfter=0,
        ),
        "day_heading": ParagraphStyle(
            "DayHeading",
            fontSize=14,
            leading=18,
            textColor=C_PRIMARY,
            fontName="Helvetica-Bold",
            spaceBefore=12,
            spaceAfter=4,
        ),
        "transit_banner": ParagraphStyle(
            "TransitBanner",
            fontSize=10,
            leading=14,
            textColor=HexColor("#9A3412"),
            fontName="Helvetica-Bold",
            spaceBefore=2,
            spaceAfter=6,
        ),
        "place_name": ParagraphStyle(
            "PlaceName",
            fontSize=11,
            leading=14,
            textColor=C_DARK,
            fontName="Helvetica-Bold",
            spaceBefore=3,
            spaceAfter=1,
        ),
        "place_dist": ParagraphStyle(
            "PlaceDist",
            fontSize=9,
            leading=12,
            textColor=C_GREEN,
            fontName="Helvetica",
            spaceAfter=1,
        ),
        "place_desc": ParagraphStyle(
            "PlaceDesc",
            fontSize=9.5,
            leading=13.5,
            textColor=C_MUTED,
            fontName="Helvetica",
            spaceAfter=5,
        ),
        "note_item": ParagraphStyle(
            "NoteItem",
            fontSize=9,
            leading=13,
            textColor=C_MUTED,
            fontName="Helvetica-Oblique",
            spaceAfter=3,
        ),
        "footer": ParagraphStyle(
            "DocFooter",
            fontSize=8,
            leading=10,
            textColor=C_MUTED,
            alignment=TA_CENTER,
            fontName="Helvetica",
        ),
    }


def _footer_canvas(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(C_MUTED)
    page_str = f"Page {doc.page} | Curated by AI Travel Planner"
    canvas.drawCentredString(A4[0] / 2.0, 1.2 * cm, page_str)
    canvas.restoreState()


def generate_pdf_itinerary(trip_data: Dict[str, Any]) -> bytes:
    """Generate a publication-grade PDF itinerary using ReportLab."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.6 * cm,
        leftMargin=1.6 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.8 * cm,
    )

    styles = _build_pdf_styles()
    story = []

    # Title & Subtitle
    destination = normalize_uppercase(trip_data.get("destination", "YOUR DESTINATION"))
    origin = normalize_uppercase(trip_data.get("origin", ""))
    duration = trip_data.get("duration_days", 3)
    route_str = trip_data.get("route_str", destination)
    total_km = trip_data.get("total_distance_km", 0.0)
    budget = trip_data.get("budget_tier", "MODERATE").title()
    style = trip_data.get("travel_style", "BALANCED").title()
    transport = trip_data.get("transport_mode", "DRIVING").title()

    story.append(Paragraph(f"TRAVEL ITINERARY: {destination}", styles["title"]))
    origin_text = f"Departing from {origin} • " if origin else ""
    story.append(Paragraph(f"{origin_text}{duration} Days • {style} Pace • {budget} Tier", styles["subtitle"]))

    # Summary Stats Table
    summary_data = [
        [
            Paragraph("PRIMARY ROUTE", styles["summary_label"]),
            Paragraph("TOTAL DISTANCE", styles["summary_label"]),
            Paragraph("TRANSPORT", styles["summary_label"]),
            Paragraph("BUDGET TIER", styles["summary_label"]),
        ],
        [
            Paragraph(_escape(route_str[:32] + ("..." if len(route_str) > 32 else "")), styles["summary_value"]),
            Paragraph(f"{total_km:.1f} km", styles["summary_value"]),
            Paragraph(transport, styles["summary_value"]),
            Paragraph(budget, styles["summary_value"]),
        ],
    ]
    summary_table = Table(summary_data, colWidths=[5.4 * cm, 3.8 * cm, 4.0 * cm, 4.0 * cm])
    summary_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), C_LIGHT_BG),
            ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, C_BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ])
    )
    story.append(summary_table)
    story.append(Spacer(1, 10))

    # Daily Schedule Breakdown
    structured = trip_data.get("structured_plan", {})
    days_list = structured.get("days", [])

    for day in days_list:
        day_num = day.get("day", 1)
        title = day.get("title", f"Day {day_num}")
        story.append(Paragraph(f"• {_escape(title)}", styles["day_heading"]))
        story.append(HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceBefore=1, spaceAfter=6))

        inter_city = day.get("inter_city")
        if inter_city:
            story.append(Paragraph(f"🚗 <b>Transit:</b> {_escape(inter_city)}", styles["transit_banner"]))

        must_visit = day.get("must_visit", [])
        if must_visit:
            for p in must_visit:
                name = p.get("name", "")
                dist = p.get("distance", "")
                d_time = p.get("drive_time", "")
                e_time = p.get("explore_time", "")
                desc = p.get("description", "")

                meta_parts = [m for m in [dist, d_time, e_time] if m]
                meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""

                story.append(Paragraph(f"★ {_escape(name)}{_escape(meta_str)}", styles["place_name"]))
                if desc:
                    story.append(Paragraph(f"{_escape(desc)}", styles["place_desc"]))

        optional = day.get("optional", [])
        if optional:
            for p in optional:
                name = p.get("name", "")
                dist = p.get("distance", "")
                desc = p.get("description", "")
                meta_str = f" ({dist})" if dist else ""
                story.append(Paragraph(f"○ [Optional] {_escape(name)}{_escape(meta_str)}", styles["place_name"]))
                if desc:
                    story.append(Paragraph(f"{_escape(desc)}", styles["place_desc"]))

        dining = day.get("dining", [])
        if dining:
            story.append(Paragraph("<b>Best Places to Eat:</b>", styles["place_name"]))
            for p in dining:
                name = p.get("name", "")
                dist = p.get("distance", "")
                desc = p.get("description", "")
                meta_str = f" ({dist})" if dist else ""
                story.append(Paragraph(f"• {_escape(name)}{_escape(meta_str)}", styles["place_name"]))
                if desc:
                    story.append(Paragraph(f"{_escape(desc)}", styles["place_desc"]))

        shopping = day.get("shopping", [])
        if shopping:
            story.append(Paragraph("<b>Shopping & Local Bazaars:</b>", styles["place_name"]))
            for p in shopping:
                name = p.get("name", "")
                dist = p.get("distance", "")
                desc = p.get("description", "")
                meta_str = f" ({dist})" if dist else ""
                story.append(Paragraph(f"• {_escape(name)}{_escape(meta_str)}", styles["place_name"]))
                if desc:
                    story.append(Paragraph(f"{_escape(desc)}", styles["place_desc"]))

        notes = day.get("notes", [])
        if notes:
            for n in notes:
                story.append(Paragraph(f"💡 {_escape(n)}", styles["note_item"]))

        story.append(Spacer(1, 6))

    # Cost Breakdown Section
    cost_data = trip_data.get("cost_estimate", {})
    items = cost_data.get("items", [])
    if items:
        story.append(Spacer(1, 10))
        story.append(Paragraph("Estimated Travel Budget Breakdown", styles["day_heading"]))
        story.append(HRFlowable(width="100%", thickness=0.5, color=C_BORDER, spaceBefore=1, spaceAfter=6))

        cost_table_rows = [
            [
                Paragraph("CATEGORY", styles["summary_label"]),
                Paragraph("BREAKDOWN", styles["summary_label"]),
                Paragraph("ESTIMATED TOTAL", styles["summary_label"]),
            ]
        ]
        for item in items:
            cost_table_rows.append([
                Paragraph(_escape(item.get("category", "")), styles["summary_value"]),
                Paragraph(_escape(item.get("breakdown", "")), styles["place_desc"]),
                Paragraph(_escape(item.get("total", "")), styles["summary_value"]),
            ])

        grand_total = cost_data.get("total", "")
        if grand_total:
            cost_table_rows.append([
                Paragraph("<b>GRAND TOTAL</b>", styles["summary_value"]),
                Paragraph("Estimated for 2 travelers", styles["place_desc"]),
                Paragraph(f"<b>{_escape(grand_total)}</b>", styles["summary_value"]),
            ])

        cost_tbl = Table(cost_table_rows, colWidths=[5.0 * cm, 8.2 * cm, 4.0 * cm])
        cost_tbl.setStyle(
            TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), C_LIGHT_BG),
                ("BOX", (0, 0), (-1, -1), 0.5, C_BORDER),
                ("INNERGRID", (0, 0), (-1, -1), 0.25, C_BORDER),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ])
        )
        story.append(cost_tbl)

    doc.build(story, onFirstPage=_footer_canvas, onLaterPages=_footer_canvas)
    buffer.seek(0)
    return buffer.getvalue()


def generate_ics_calendar(trip_data: Dict[str, Any], start_date: Optional[datetime] = None) -> bytes:
    """Generate calendar .ics byte content for the generated itinerary."""
    structured = trip_data.get("structured_plan", {})
    days_list = structured.get("days", [])
    if not days_list:
        markdown_text = trip_data.get("markdown", "")
        return generate_ics_content(markdown_text, start_date=start_date)
    return generate_ics_content(days_list, start_date=start_date)
