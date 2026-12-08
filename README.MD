# AI Travel Agent

A Flask-based travel planning portal that generates structured day-by-day itineraries with route optimization, interactive OpenStreetMap routing & place pins, local dining and shopping recommendations, multi-currency budget estimates, and print-ready PDF / Calendar (`.ics`) exports.

Works **with** an AI provider (`Gemini`, `OpenAI`, or `DeepSeek`) or **without any paid API keys** using the built-in **Wikipedia + OpenStreetMap (Overpass/Nominatim/OSRM)** fallback engine.

---

## Key Features

- **Single-Agent Structured Planning:** Uses `agno` with a unified `TripOutput` Pydantic schema (`DayPlan` + `CostEstimate`) to generate attractions, dining, shopping, cultural notes, and budgets in a single LLM call.
- **Zero-API-Key Real-Places Fallback:** Automatically falls back to Wikipedia Geosearch, OpenStreetMap Overpass, and Nominatim when no AI key is configured or when an API quota/rate limit is hit.
- **Interactive Route & POI Map:** Visualizes city stops, driving routes, and daily attractions, restaurants, and markets using **Leaflet.js** and OpenStreetMap tiles.
- **SQLite Persistence & Shareable Links:** Saves itineraries in `.cache/trips.db` with shareable `/itinerary/<trip_id>` URLs, recent trip history, and TTL-based itinerary caching.
- **Multi-Currency & Traveler Scaling:** Supports `start_date`, `travelers` (1–20), and `currency` (`INR`, `USD`, `EUR`, `GBP`) across the planner, UI, and budget tables.
- **One-Click Exports:**
  - **PDF:** Styled multi-day itinerary and expense breakdown via `ReportLab` (`/export/pdf`).
  - **Calendar:** `.ics` schedule compatible with Google Calendar, Apple Calendar, and Outlook (`/export/ics`).
- **Security Hardened:** CSRF protection (`Flask-WTF`), rate limiting (`Flask-Limiter`), and Content Security Policy headers (`Flask-Talisman`).

---

## Project Structure

```text
ai_travel_agent/
├── run.py                      # Flask entry point
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── app/
│   ├── __init__.py             # Flask application factory
│   ├── config.py               # Environment configs (dev/test/prod)
│   ├── extensions.py           # CSRF, Limiter, Talisman instances
│   ├── forms.py                # WTForms TripPlannerForm
│   ├── security.py             # CSP & rate-limit error handlers
│   ├── utils.py                # Normalization, Haversine, ICS helpers
│   ├── routes/
│   │   ├── main.py             # /, /itinerary, /itinerary/<trip_id>, /about
│   │   ├── api.py              # /api/generate-plan, /api/optimize-route, /api/lookup-distance
│   │   └── exports.py          # /export/pdf, /export/ics
│   └── services/
│       ├── ai_planner.py       # Single-agent AI pipeline + fallback engine
│       ├── places_service.py   # Wikipedia + OpenStreetMap place discovery
│       ├── geo_service.py      # Nominatim geocoding & OSRM distance matrix
│       ├── search_service.py   # Optional SerpAPI hotel/flight lookup
│       ├── trip_store.py       # SQLite trip persistence & itinerary cache
│       └── export_service.py   # ReportLab PDF & ICS generators
├── static/
│   ├── css/                    # Design tokens (tokens.css) & styles (main.css)
│   └── js/                     # Theme toggle & async planner handlers
├── templates/                  # Jinja2 templates & error pages (404, 429, 500)
└── tests/                      # Pytest suite
```

---

## Quickstart

### 1. Clone & Create a Virtual Environment

```bash
git clone https://github.com/chirag1981/ai-travel-planner.git
cd ai-travel-planner
python -m venv venv
```

Activate the environment:
- **Windows (PowerShell):** `.\venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source venv/bin/activate`

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables (Optional)

Copy `.env.example` to `.env` and add your keys if you want AI-curated prose or live hotel/flight pricing:

```bash
cp .env.example .env
```

| Variable | Required? | Purpose |
| :--- | :--- | :--- |
| `AI_PROVIDER` | Optional | Default provider (`gemini`, `openai`, or `deepseek`) |
| `GEMINI_API_KEY` | Optional | Google Gemini API key (e.g. `gemini-2.5-flash` free tier) |
| `GEMINI_MODEL` | Optional | Gemini model ID (defaults to `gemini-2.5-flash`) |
| `OPENAI_API_KEY` | Optional | OpenAI API key |
| `DEEPSEEK_API_KEY` | Optional | DeepSeek API key |
| `SERP_API_KEY` | Optional | Live Google Hotels & Flights pricing via SerpAPI |
| `FLASK_SECRET_KEY` | Recommended | Flask session signing key |

> **Note:** If no AI key is set, the app automatically runs on the free Wikipedia + OpenStreetMap fallback engine.

### 4. Run the Application

```bash
python run.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## Running Tests

```bash
pytest -v
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/generate-plan` | Generate and persist a structured itinerary + budget |
| `POST` | `/api/optimize-route` | Optimize multi-city stop order |
| `POST` | `/api/lookup-distance` | Fast OSRM driving distance lookup between two cities |
| `GET` | `/export/pdf` | Download current or `?trip_id=<id>` itinerary as PDF |
| `GET` | `/export/ics` | Download current or `?trip_id=<id>` itinerary as `.ics` |
