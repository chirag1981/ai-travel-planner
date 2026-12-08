from datetime import date
from flask_wtf import FlaskForm
from wtforms import (
    DateField,
    IntegerField,
    SelectField,
    StringField,
    SubmitField,
    TextAreaField,
)
from wtforms.validators import DataRequired, Length, NumberRange, Optional
from app.utils import normalize_uppercase


class TripPlannerForm(FlaskForm):
    """
    Form for configuring travel preferences, destinations, and AI model parameters.
    Enforces uppercase normalization on key identifying fields.
    """

    origin = StringField(
        "Starting Point (Origin)",
        validators=[Optional(), Length(max=100, message="Origin must be under 100 characters.")],
        render_kw={
            "class": "form-control uppercase-input",
            "placeholder": "E.G. NEW YORK, LONDON, MUMBAI",
            "autocomplete": "off",
        },
    )

    destination = StringField(
        "Primary Destination",
        validators=[
            DataRequired(message="Primary destination is required."),
            Length(min=2, max=100, message="Destination must be between 2 and 100 characters."),
        ],
        render_kw={
            "class": "form-control uppercase-input",
            "placeholder": "E.G. PARIS, TOKYO, GOA",
            "autocomplete": "off",
        },
    )

    stops = StringField(
        "Additional Stops (Multi-City Route)",
        validators=[Optional(), Length(max=255, message="Stops string must be under 255 characters.")],
        render_kw={
            "class": "form-control uppercase-input",
            "placeholder": "E.G. FLORENCE, VENICE, MILAN (COMMA SEPARATED)",
            "autocomplete": "off",
        },
    )

    duration = IntegerField(
        "Duration (Days)",
        default=3,
        validators=[
            DataRequired(message="Duration is required."),
            NumberRange(min=1, max=30, message="Duration must be between 1 and 30 days."),
        ],
        render_kw={
            "class": "form-control",
            "min": "1",
            "max": "30",
        },
    )

    start_date = DateField(
        "Start Date",
        default=date.today,
        validators=[Optional()],
        render_kw={"class": "form-control"},
    )

    travelers = IntegerField(
        "Travelers",
        default=2,
        validators=[
            Optional(),
            NumberRange(min=1, max=20, message="Travelers must be between 1 and 20."),
        ],
        render_kw={"class": "form-control", "min": "1", "max": "20"},
    )

    currency = SelectField(
        "Currency",
        choices=[
            ("INR", "INR (₹)"),
            ("USD", "USD ($)"),
            ("EUR", "EUR (€)"),
            ("GBP", "GBP (£)"),
        ],
        default="INR",
        render_kw={"class": "form-select"},
    )

    budget_tier = SelectField(
        "Budget Preference",
        choices=[
            ("BACKPACKER", "Backpacker (Budget-Friendly)"),
            ("MODERATE", "Moderate (Balanced Comfort)"),
            ("LUXURY", "Luxury (Premium Experience)"),
        ],
        default="MODERATE",
        render_kw={"class": "form-select uppercase-input"},
    )

    travel_style = SelectField(
        "Travel Pace & Style",
        choices=[
            ("BALANCED", "Balanced (Highlights & Relaxation)"),
            ("RELAXED", "Relaxed (Leisurely Exploration)"),
            ("FAST_PACED", "Fast-Paced (See Everything)"),
            ("CULTURAL", "Cultural & Historic Immersion"),
            ("ADVENTURE", "Adventure & Nature Focus"),
            ("FOODIE", "Culinary & Foodie Tour"),
        ],
        default="BALANCED",
        render_kw={"class": "form-select uppercase-input"},
    )

    transport_mode = SelectField(
        "Primary Transport",
        choices=[
            ("DRIVING", "Driving / Rental Car"),
            ("FLIGHT", "Flights"),
            ("TRANSIT", "Public Transit / Trains"),
        ],
        default="DRIVING",
        render_kw={"class": "form-select uppercase-input"},
    )

    model_provider = SelectField(
        "AI Intelligence Engine",
        choices=[
            ("gemini", "Google Gemini (Gemini 2.5 Pro / Flash)"),
            ("openai", "OpenAI (GPT-4o)"),
            ("deepseek", "DeepSeek (DeepSeek V3 / R1)"),
            ("fallback", "Deterministic Smart Engine (Offline/Fallback)"),
        ],
        default="gemini",
        render_kw={"class": "form-select"},
    )

    custom_interests = TextAreaField(
        "Special Interests or Requirements",
        validators=[Optional(), Length(max=500, message="Notes must be under 500 characters.")],
        render_kw={
            "class": "form-control",
            "rows": 3,
            "placeholder": "E.g., Vegetarian restaurants, kid-friendly parks, art museums, accessibility needs...",
        },
    )

    submit = SubmitField(
        "Generate Itinerary",
        render_kw={"class": "btn btn-primary btn-generate"},
    )

    def normalize_fields(self):
        """Sanitize and normalize key identifying fields to uppercase."""
        if self.origin.data:
            self.origin.data = normalize_uppercase(self.origin.data)
        if self.destination.data:
            self.destination.data = normalize_uppercase(self.destination.data)
        if self.stops.data:
            cleaned_stops = [normalize_uppercase(s) for s in self.stops.data.split(",") if s.strip()]
            self.stops.data = ", ".join(cleaned_stops)
        if self.budget_tier.data:
            self.budget_tier.data = normalize_uppercase(self.budget_tier.data)
        if self.travel_style.data:
            self.travel_style.data = normalize_uppercase(self.travel_style.data)
        if self.transport_mode.data:
            self.transport_mode.data = normalize_uppercase(self.transport_mode.data)
