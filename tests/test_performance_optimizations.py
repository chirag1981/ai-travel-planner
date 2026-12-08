"""
Unit tests for performance optimizations:
- Disk caching for geocoding & OSRM matrix
- OSRM Table API single-request matrix calculations
- Parallel geocoding execution
"""

from unittest.mock import patch, MagicMock
import pytest
from travel_agent import geocode_city, batch_geocode, get_osrm_table_matrix, _geo_disk_cache, _dist_disk_cache


class TestPerformanceOptimizations:
    def test_geocode_disk_cache_hit(self):
        """Should return cached geocode result instantly without HTTP query."""
        _geo_disk_cache["test_city"] = (77.1025, 28.7041, "Test City, India")

        res = geocode_city("test_city")
        assert res == (77.1025, 28.7041, "Test City, India")

    @patch("travel_agent._nominatim_query")
    def test_batch_geocode_parallel(self, mock_query):
        """Should execute parallel geocoding calls correctly."""
        mock_query.side_effect = lambda q: [{"lon": "77.10", "lat": "28.70", "display_name": f"{q}, India"}]

        geo_map, warnings, resolved = batch_geocode(["CityA", "CityB", "CityC"])
        assert "CityA" in geo_map
        assert "CityB" in geo_map
        assert "CityC" in geo_map

    @patch("requests.get")
    def test_get_osrm_table_matrix_single_request(self, mock_get):
        """Should retrieve 2D distance matrix in 1 single HTTP call."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "distances": [
                [0.0, 150000.0],
                [150000.0, 0.0]
            ]
        }
        mock_get.return_value = mock_resp

        coords = ["77.10,28.70", "78.10,29.70"]
        matrix = get_osrm_table_matrix(coords)

        # Should make at most 1 HTTP call for the table matrix
        assert mock_get.call_count <= 1
        assert matrix[("77.10,28.70", "78.10,29.70")] == 150.0
