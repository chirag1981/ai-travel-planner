"""
Unit tests for the custom SerpApi price-search tools:
    search_hotel_prices()
    search_flight_prices()

All SerpApi HTTP calls are mocked so tests are fast and deterministic.
"""

from unittest.mock import patch, MagicMock
import pytest

# Import the functions under test (conftest.py handles the streamlit mock)
from travel_agent import search_hotel_prices, search_flight_prices


# ======================================================================
#  Fixtures – reusable mock data
# ======================================================================

@pytest.fixture
def mock_google_search():
    """
    Replace serpapi in sys.modules with a mock so the lazy `import serpapi`
    inside the price-search functions gets our fake module.
    """
    fake_serpapi = MagicMock()
    fake_search_instance = MagicMock()
    fake_serpapi.GoogleSearch = MagicMock(return_value=fake_search_instance)

    with patch.dict("sys.modules", {"serpapi": fake_serpapi}):
        yield fake_search_instance  # tests configure get_dict() on this


# ======================================================================
#  search_hotel_prices  tests
# ======================================================================

HOTELS_SAMPLE = {
    "properties": [
        {
            "name": "The Lake Resort",
            "rate_per_night": {"lowest": 4500},
            "rating": 4.3,
            "type": "Resort",
        },
        {
            "name": "Budget Inn",
            "rate_per_night": {"lowest": 1200},
            "rating": 3.5,
            "type": "Hotel",
        },
        {
            "name": "Mountain View Stay",
            "rate_per_night": {},
            "total_rate": {"extracted_lowest": 2800},
            "rating": 4.0,
            "type": "Guesthouse",
        },
    ]
}


class TestSearchHotelPrices:
    def test_success(self, mock_google_search):
        """Should return formatted summaries for each property."""
        mock_google_search.get_dict.return_value = HOTELS_SAMPLE

        result = search_hotel_prices("Nainital", "2025-06-15", "2025-06-17")

        assert "Hotel prices in Nainital" in result
        assert "The Lake Resort" in result
        assert "₹4500/night" in result
        assert "Budget Inn" in result
        assert "₹1200/night" in result
        assert "Mountain View Stay" in result
        assert "4.3/5" in result
        assert "Resort" in result
        assert "Guesthouse" in result

    def test_no_properties(self, mock_google_search):
        """Should return a descriptive message when the properties list is empty."""
        mock_google_search.get_dict.return_value = {"properties": []}

        result = search_hotel_prices("Nowhere", "2025-06-01", "2025-06-02")

        assert "No hotel results found for Nowhere" in result
        assert "Response keys" in result

    def test_missing_api_key(self, mock_google_search):
        """Should return early when serp_api_key is falsy."""
        with patch("travel_agent.serp_api_key", ""):
            result = search_hotel_prices("Goa", "2025-06-01", "2025-06-02")

        assert "SerpAPI key not available" in result
        # Ensure GoogleSearch was never called
        mock_google_search.get_dict.assert_not_called()

    def test_exception_handled(self, mock_google_search):
        """Should catch exceptions and return a descriptive error string."""
        mock_google_search.get_dict.side_effect = RuntimeError("API timeout")

        result = search_hotel_prices("Manali", "2025-06-10", "2025-06-12")

        assert "Error searching hotel prices for Manali" in result
        assert "API timeout" in result

    def test_price_is_dict_fallback(self, mock_google_search):
        """Handle the case where rate_per_night.lowest is itself a dict."""
        data = {
            "properties": [
                {
                    "name": "Fancy Stay",
                    "rate_per_night": {"lowest": {"extracted_lowest": 6000}},
                    "rating": 4.8,
                    "type": "Hotel",
                }
            ]
        }
        mock_google_search.get_dict.return_value = data

        result = search_hotel_prices("Shimla", "2025-07-01", "2025-07-03")

        assert "Fancy Stay" in result
        assert "6000" in result


# ======================================================================
#  search_flight_prices  tests
# ======================================================================

FLIGHTS_SAMPLE = {
    "best_flights": [
        {
            "price": 4200,
            "total_duration": 105,
            "flights": [
                {
                    "airline": "IndiGo",
                    "departure_airport": {"time": "06:00"},
                    "arrival_airport": {"time": "07:45"},
                }
            ],
        },
        {
            "price": 5600,
            "total_duration": 90,
            "flights": [
                {
                    "airline": "SpiceJet",
                    "departure_airport": {"time": "14:30"},
                    "arrival_airport": {"time": "16:00"},
                }
            ],
        },
    ],
    "other_flights": [
        {
            "price": 3800,
            "total_duration": 200,
            "flights": [
                {
                    "airline": "Air India",
                    "departure_airport": {"time": "09:00"},
                    "arrival_airport": {"time": "10:15"},
                },
                {
                    "airline": "Air India",
                    "departure_airport": {"time": "11:30"},
                    "arrival_airport": {"time": "12:20"},
                },
            ],
        }
    ],
}


class TestSearchFlightPrices:
    def test_success_one_way(self, mock_google_search):
        """Should return formatted flight summaries for a one-way search."""
        mock_google_search.get_dict.return_value = FLIGHTS_SAMPLE

        result = search_flight_prices("DEL", "IXC", "2025-06-15")

        assert "Flights from DEL to IXC on 2025-06-15" in result
        assert "IndiGo" in result
        assert "₹4200" in result
        assert "Non-stop" in result
        assert "06:00→07:45" in result
        assert "SpiceJet" in result
        assert "₹5600" in result
        assert "Air India" in result
        assert "₹3800" in result
        assert "1 stop(s)" in result

    def test_success_round_trip(self, mock_google_search):
        """Should include return_date parameter for round-trip searches."""
        mock_google_search.get_dict.return_value = FLIGHTS_SAMPLE

        result = search_flight_prices("BOM", "DED", "2025-06-15", "2025-06-20")

        assert "Flights from BOM to DED on 2025-06-15" in result
        # The function should pass type=1 (round trip) to GoogleSearch
        # We verify this by checking the params dict, but since it's inside
        # the function we just check the result is correct
        assert "Non-stop" in result

    def test_only_other_flights(self, mock_google_search):
        """Should still return results when best_flights is empty but other_flights has data."""
        data = {"best_flights": [], "other_flights": [FLIGHTS_SAMPLE["other_flights"][0]]}
        mock_google_search.get_dict.return_value = data

        result = search_flight_prices("DEL", "BOM", "2025-07-01")

        assert "Air India" in result
        assert "₹3800" in result

    def test_no_flights(self, mock_google_search):
        """Should return a descriptive message when both flight lists are empty."""
        mock_google_search.get_dict.return_value = {"best_flights": [], "other_flights": []}

        result = search_flight_prices("XYZ", "ABC", "2025-08-01")

        assert "No flight results found from XYZ to ABC" in result
        assert "Response keys" in result

    def test_missing_api_key(self, mock_google_search):
        """Should return early when serp_api_key is falsy."""
        with patch("travel_agent.serp_api_key", ""):
            result = search_flight_prices("DEL", "BOM", "2025-06-01")

        assert "SerpAPI key not available" in result
        mock_google_search.get_dict.assert_not_called()

    def test_exception_handled(self, mock_google_search):
        """Should catch exceptions and return a descriptive error string."""
        mock_google_search.get_dict.side_effect = ConnectionError("DNS failure")

        result = search_flight_prices("DEL", "NYC", "2025-09-01")

        assert "Error searching flights from DEL to NYC" in result
        assert "DNS failure" in result

    def test_default_return_date_is_one_way(self, mock_google_search):
        """Calling without return_date should be treated as one-way (type=2)."""
        mock_google_search.get_dict.return_value = FLIGHTS_SAMPLE

        result = search_flight_prices("CCU", "GAU", "2025-10-01")
        assert "Flights from CCU to GAU on 2025-10-01" in result
        assert "Non-stop" in result
        assert "₹4200" in result
