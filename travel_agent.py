import streamlit as st
import requests
import os
from dotenv import load_dotenv

# Agno (formerly Phidata) & AI Imports
from agno.agent import Agent
from agno.tools.serpapi import SerpApiTools
from agno.models.openai import OpenAIChat
from agno.models.google import Gemini

# ReportLab PDF
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.colors import HexColor
from io import BytesIO
import re

# ── 1. Setup & API Keys ───────────────────────────────────────────────────────
load_dotenv(override=True)
openai_api_key = os.getenv("OPENAI_API_KEY")
serp_api_key   = os.getenv("SERP_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")

st.set_page_config(page_title="AI Spiritual & Nature Planner", page_icon="🏔️", layout="wide")

# ── 2. Model selector ─────────────────────────────────────────────────────────
def get_model(choice):
    if "Gemini" in choice:
        return Gemini(id="gemini-3-flash-preview", api_key=gemini_api_key)
    return OpenAIChat(id="gpt-4o-mini", api_key=openai_api_key)

# ── 3. Distance matrix ────────────────────────────────────────────────────────
@st.cache_data
def get_distance_matrix(locations):
    try:
        coords = []
        for loc in locations:
            res = requests.get(
                f"https://nominatim.openstreetmap.org/search?q={loc},India&format=json",
                headers={"User-Agent": "travel-agent-v3"}
            ).json()
            if res:
                coords.append(f"{res[0]['lon']},{res[0]['lat']}")
        if len(coords) < 2:
            return 0
        url = f"https://router.project-osrm.org/route/v1/driving/{';'.join(coords)}?overview=false"
        data = requests.get(url).json()
        return round(data['routes'][0]['distance'] / 1000, 1)
    except:
        return 0

# ── 4. PDF colour palette ─────────────────────────────────────────────────────
C_DARK       = HexColor("#2C3E50")
C_DAY        = HexColor("#C0392B")
C_MUST       = HexColor("#27AE60")
C_OPTIONAL   = HexColor("#F39C12")
C_SUMMARY_BG = HexColor("#EAF2F8")
C_RULE       = HexColor("#BDC3C7")
C_BODY       = HexColor("#2C3E50")
C_DIST       = HexColor("#117A65")
C_DESC       = HexColor("#626567")

# ── 5. PDF styles ─────────────────────────────────────────────────────────────
def _build_styles():
    return {
        "title": ParagraphStyle(
            "DocTitle", fontSize=22, leading=28, textColor=C_DARK,
            alignment=TA_CENTER, fontName="Helvetica-Bold", spaceAfter=4),
        "subtitle": ParagraphStyle(
            "Subtitle", fontSize=11, leading=16, textColor=HexColor("#7F8C8D"),
            alignment=TA_CENTER, fontName="Helvetica", spaceAfter=16),
        "summary_label": ParagraphStyle(
            "SummaryLabel", fontSize=8, leading=12,
            textColor=HexColor("#7F8C8D"), fontName="Helvetica", spaceAfter=1),
        "summary_value": ParagraphStyle(
            "SummaryValue", fontSize=10, leading=14,
            textColor=C_DARK, fontName="Helvetica-Bold", spaceAfter=0),
        "day_heading": ParagraphStyle(
            "DayHeading", fontSize=13, leading=18, textColor=C_DAY,
            fontName="Helvetica-Bold", spaceBefore=12, spaceAfter=2),
        "section_label": ParagraphStyle(
            "SectionLabel", fontSize=10, leading=14,
            fontName="Helvetica-Bold", spaceBefore=6, spaceAfter=3),
        "place_name": ParagraphStyle(
            "PlaceName", fontSize=10, leading=14, textColor=C_DARK,
            fontName="Helvetica-Bold", spaceAfter=0),
        "place_dist": ParagraphStyle(
            "PlaceDist", fontSize=8, leading=12, textColor=C_DIST,
            fontName="Helvetica", spaceAfter=0),
        "place_desc": ParagraphStyle(
            "PlaceDesc", fontSize=9, leading=13, textColor=C_DESC,
            fontName="Helvetica-Oblique", spaceAfter=6),
        "body": ParagraphStyle(
            "Body", fontSize=10, leading=15, textColor=C_BODY,
            fontName="Helvetica", spaceAfter=3),
        "prose": ParagraphStyle(
            "Prose", fontSize=9, leading=14, textColor=HexColor("#5D6D7E"),
            fontName="Helvetica", spaceAfter=4),
        "inter_city": ParagraphStyle(
            "InterCity", fontSize=10, leading=14, textColor=HexColor("#1A5276"),
            fontName="Helvetica-Bold", spaceBefore=4, spaceAfter=6, leftIndent=8),
    }

# ── 6. Summary card table ─────────────────────────────────────────────────────
def _summary_table(stats, styles):
    trip_type = stats.get("trip_type", "One Way") 
    data = [
        [Paragraph("TRANSPORT MODE", styles["summary_label"]),
         Paragraph(f"ROAD DISTANCE ({trip_type.upper()})", styles["summary_label"]),
         Paragraph("EST. FUEL COST", styles["summary_label"]),
         Paragraph("ORIGIN",         styles["summary_label"])],
        [Paragraph(stats.get("mode", "-"),        styles["summary_value"]),
         Paragraph(f"{stats.get('km', 0)} km",    styles["summary_value"]),
         Paragraph(f"INR {stats.get('cost', 0)}", styles["summary_value"]),
         Paragraph(stats.get("start", "-"),       styles["summary_value"])],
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

# ── 7. Helpers ────────────────────────────────────────────────────────────────
def _escape(text):
    return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;"))

def _parse_place_line(content):
    """
    Parses:  'Abbey Falls (6 km | 15 min drive | 1 hr to explore) - Stunning waterfall'
    Returns: (name, dist_info, description)
    """
    m = re.match(r"^(.+?)\s*\(([^)]+)\)\s*(?:-\s*(.+))?$", content)
    if m:
        return m.group(1).strip(), m.group(2).strip(), (m.group(3) or "").strip()
    return content, "", ""

def _place_row(name, dist_info, description, styles, is_optional=False):
    """
    Renders a place as a clean 3-line card:
      Line 1: ● Place Name  (bold)
      Line 2:   ↳ dist info  (green)
      Line 3:   description  (grey italic)
    """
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

# ── 8. Itinerary parser ───────────────────────────────────────────────────────
def _parse_itinerary(plan_text, styles):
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
        # skip empty dash lines
        if line in ("-", "—", "–", "• —", "•—"):
            continue
        if not line:
            flowables.append(Spacer(1, 3))
            continue
        lo = line.lower()

        # Day heading
        if re.match(r"^day\s*\d+", lo):
            in_optional = False
            flowables.append(Spacer(1, 4))
            flowables.append(HRFlowable(width="100%", thickness=1, color=C_DAY, spaceAfter=3))
            flowables.append(Paragraph(_escape(line), styles["day_heading"]))
            continue

        # Must Visit label
        if ("must visit" in lo or "must-visit" in lo or lo.startswith("must")) and not lo.startswith(("-", "*", "•")):
            in_optional = False
            flowables.append(Paragraph(
                '<font color="#1E8449"><b>&#9733;  Must Visit</b></font>',
                styles["section_label"]
            ))
            continue

        # Optional label
        if ("extra time" in lo or "optional" in lo) and not lo.startswith(("-", "*", "•")):
            in_optional = True
            flowables.append(Paragraph(
                '<font color="#B7770D"><b>&#9672;  Optional — If You Have Time</b></font>',
                styles["section_label"]
            ))
            continue

        # Inter-city drive line  e.g. "Drive from X to Y (120 km | 4 hrs)"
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
        
        # Cost estimate section heading
        if "cost estimate" in lo:
            flowables.append(Spacer(1, 6))
            flowables.append(HRFlowable(width="100%", thickness=1, color=C_DAY, spaceAfter=4))
            flowables.append(Paragraph(
                '<font color="#1A5276"><b>&#128181;  Estimated Trip Cost</b></font>',
                styles["section_label"]
            ))
            continue

        # Total line inside cost section
        if lo.startswith("- total"):
            flowables.append(Paragraph(
                f'<font color="#C0392B"><b>{_escape(line[1:].strip())}</b></font>',
                styles["place_name"]
            ))
            continue

        # Numbered item  1. / 2.
        num_match = re.match(r"^(\d+)[.)]\s+(.*)", line)
        if num_match:
            name, dist, desc = _parse_place_line(num_match.group(2))
            flowables.extend(_place_row(name, dist, desc, styles, is_optional=in_optional))
            continue

        # Bullet item  - / * / •
        if line.startswith(("-", "*", "•", "\u2013")):
            name, dist, desc = _parse_place_line(line[1:].strip())
            flowables.extend(_place_row(name, dist, desc, styles, is_optional=in_optional))
            continue

        # Section header (ALL CAPS or ends with colon)
        if (line.isupper() and len(line) < 80) or re.match(r"^[A-Z].{0,60}:$", line):
            flowables.append(Paragraph(f"<b>{_escape(line)}</b>", styles["body"]))
            continue
        
        

        # Plain prose
        flowables.append(Paragraph(_escape(line), styles["prose"]))

    return flowables

# ── 9. Page footer ────────────────────────────────────────────────────────────
def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(HexColor("#95A5A6"))
    canvas.drawCentredString(
        A4[0] / 2, 1.2 * cm,
        f"Page {doc.page}  |  Your Spiritual & Nature Itinerary"
    )
    canvas.restoreState()

# ── 10. Main PDF builder ──────────────────────────────────────────────────────
def generate_improved_pdf(plan_text, stats):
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
    story.extend(_parse_itinerary(plan_text, styles))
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

# ── 11. Streamlit itinerary renderer ─────────────────────────────────────────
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
        elif line.lower().startswith("day"):
            st.markdown(f"## 📅 {line}")
        elif line.startswith("-"):
            st.markdown(f"• {line[1:].strip()}")
        else:
            st.markdown(line)

# ── 12. Streamlit UI ──────────────────────────────────────────────────────────
st.title("🏔️ Smart AI Itinerary")

col1, col2, col3 = st.columns([1, 1, 1])
with col1:
    start_point  = st.text_input("🏠 Home Location (e.g. Surat)", value="Surat")
    destinations = st.text_area("📍 Destination List",
                                value="Mangalore\nCoorg\nWayanad\nOoty\nCoimbatore", height=120)
    dest_list    = [d.strip() for d in destinations.splitlines() if d.strip()]

with col2:
    transport_mode = st.selectbox("✈️ Travel Via", ["Self-Drive Car", "Flight (Recommended)", "Train"])
    days           = st.slider("📅 Trip Duration", 1, 15, 8)
    model_choice   = st.selectbox("🤖 Brain Model", ["Gemini 3 Flash", "GPT-4o-mini"])
    budget_level   = st.selectbox("💰 Budget Level", ["Budget", "Mid-Range", "Luxury"])

with col3:
    base_fuel_price  = st.number_input("Current Fuel Price (INR/L)", value=96.50, step=0.50, format="%.2f")
    base_mileage     = st.number_input("Vehicle Mileage (km/L)",     value=15.00, step=0.50, format="%.1f")
    final_fuel_price = base_fuel_price + 0.50
    final_mileage    = base_mileage    + 0.50

# ── 13. Run planner ───────────────────────────────────────────────────────────
if st.button("🗺️ Create My Plan & Optimize Route"):
    if not dest_list:
        st.warning("Please enter at least one destination.")
    else:
        with st.status("🔍 Analyzing Route & Logistics...", expanded=True) as status:
            round_trip_locations = (
                [start_point] + dest_list + [start_point]
                if transport_mode == "Self-Drive Car" else dest_list
            )
            total_km        = get_distance_matrix(round_trip_locations)
            total_fuel_cost = round((total_km / final_mileage) * final_fuel_price, 2)

            planner = Agent(model=get_model(model_choice), instructions=[
                f"You are a travel expert helping a user from {start_point}.",
                f"Mode of transport to the region: {transport_mode}.",
                f"Duration: {days} days.",
                f"Destinations: {', '.join(dest_list)}.",
                "1. Suggest the best entry and exit cities based on route efficiency.",
                "2. If 'Flight/Train', suggest the best arrival and departure airports/stations.",
                "3. If 'Self-Drive', warn about long driving distances if applicable.",
                "4. Decide the best logical route order between destinations (avoid backtracking).",
                "5. Create a smooth travel flow (north to south or circular route).",
                "CRITICAL: For EACH destination, include ALL major sightseeing types.",
                "Each destination must cover:",
                # 🔥 NEW ENRICHMENT BLOCK (ADD HERE)
                "- Famous local food dishes and must-try eateries (include 1–2 specific places)",
                "- Iconic landmarks and photo spots",
                "- Historical or cultural significance (brief context where relevant)",
                "- Any celebrity/famous personality associations (if known)",
                "- Local shopping items or unique things to buy from that place",
                "- Natural attractions (lakes, waterfalls, viewpoints)",
                "- Cultural/religious sites (temples, monasteries, heritage)",
                "- Local experiences (markets, food streets, plantations)",
                "- Adventure/wildlife if available",
                
                "CRITICAL: For each destination, enrich the itinerary with food, culture, and local experiences.",
                "Include at least one food recommendation, one cultural/historical note, and one shopping suggestion per destination.",
                "Keep these concise and relevant — do not overload.",
                
                "Include nearby clusters and sub-destinations automatically if commonly visited together.",
                "Do not limit to 2-3 places - include 5-8 meaningful stops per destination.",
                "Ensure no major category of attraction is missed for any destination.",
                "Distribute places logically across morning, afternoon, evening.",
                "Avoid repeating generic suggestions - prefer specific, real places.",
                "Make the itinerary feel like a professional tour package with full coverage.",
                "CRITICAL: Make itinerary time-aware and realistic.",
                "Assume ~10 hours available per day including travel.",
                "Each activity should take realistic time (1-2 hours typically).",
                "Do NOT overload a day - limit to 4-5 activities max.",
                "Balance travel + sightseeing within each day.",
                "Group nearby places together to minimize travel time.",
                "CRITICAL: Prioritize places into two categories:",
                "1. Must-visit (most famous and important places)",
                "2. Optional (can be visited if time allows)",
                "Always include MUST-VISIT places in the main itinerary.",
                "List OPTIONAL places separately under 'If you have extra time'.",
                "Format Day headings clearly.",
                "Always explicitly label sections exactly as 'Must Visit' and 'If you have extra time'.",
                "Do not use markdown horizontal rules (---).",
                # Distance & time
                "CRITICAL: For EVERY place mentioned, always include distance and time inline.",
                "Format exactly like this: - Abbey Falls (6 km | 15 min drive | 1 hr to explore)",
                "For inter-city drives, format like: Drive from Coorg to Wayanad (120 km | 4 hrs)",
                "Always use real, accurate distances between places.",
                # Cost estimation
           
                "CRITICAL: At the very END of the itinerary, add a section called 'COST ESTIMATE'.",
                f"Calculate costs for EXACTLY {days} days and 2 persons.",
                f"Use {budget_level} level pricing for all cost estimates.",
                "Budget = local dhabas, budget hotels (INR 800-1500/night), shared cabs.",
                "Mid-Range = decent hotels (INR 2000-4000/night), private cab, restaurants.",
                "Luxury = resorts (INR 6000-12000/night), private AC cab, fine dining.",
                f"Calculate accommodation for exactly {days} nights.",
                "List each cost item like: - Accommodation: INR 2,000 x 8 nights = INR 16,000",
                "- Local transport: total cab/taxi charges for all inter-city travel",
                "- Entry tickets: total for all must-visit places",
                f"- Food: per person per day x {days} days x 2 persons",
                "- Miscellaneous: tips, shopping, extras",
                "Always end with: - TOTAL: INR XX,XXX (per person) / INR XX,XXX (for 2 persons)",
                "Use realistic Indian travel market rates for 2025.",
                # Formatting fixes
                "Never repeat the 'Must Visit' or 'If you have extra time' label more than once per day.",
                "Number all places sequentially within each day section (1. 2. 3. not repeating 1.)",
            ])

            final_plan = planner.run(f"Optimize these destinations: {', '.join(dest_list)}")

            st.session_state.plan  = final_plan.content
            st.session_state.stats = {
                "km": total_km, "cost": total_fuel_cost, "start": start_point,
                "price_used": final_fuel_price, "mileage_used": final_mileage,
                "mode": transport_mode,
                "trip_type": "Round Trip" if transport_mode == "Self-Drive Car" else "One Way",  # ← add this
            }
            status.update(label="✅ Itinerary Optimized!", state="complete")

# ── 14. Result display ────────────────────────────────────────────────────────
if "plan" in st.session_state:
    st.markdown("---")
    st.info(f"💡 Strategy: Traveling via **{st.session_state.stats['mode']}**")

    col_a, col_b = st.columns(2)
    is_self_drive = st.session_state.stats['mode'] == "Self-Drive Car"
    distance_label = "Round Trip Distance (incl. return to Surat)" if is_self_drive else "Total Road Distance"
    col_a.metric(distance_label, f"{st.session_state.stats['km']} km")
    if is_self_drive:
        col_b.metric("Total Fuel Cost (Round Trip)", f"₹{st.session_state.stats['cost']}")

    format_itinerary_ui(st.session_state.plan)

    pdf_bytes = generate_improved_pdf(st.session_state.plan, st.session_state.stats)
    st.download_button("📥 Download Optimized Itinerary", data=pdf_bytes,
                       file_name="Travel_Plan.pdf", mime="application/pdf")