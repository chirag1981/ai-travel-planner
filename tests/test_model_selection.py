"""
Unit tests for AI model selection logic, supporting Gemini, DeepSeek, and OpenAI.
"""

import pytest
from unittest.mock import patch, MagicMock
import os

from travel_agent import get_model


class TestModelSelection:
    @patch("travel_agent.Gemini")
    def test_get_model_gemini_flash(self, mock_gemini):
        """Should initialize Gemini model with specified model ID and API key."""
        mock_instance = MagicMock()
        mock_gemini.return_value = mock_instance

        with patch("travel_agent.gemini_api_key", "test-gemini-key"):
            model = get_model("Gemini Flash (gemini-3.8-flash)")
            mock_gemini.assert_called_once_with(id="gemini-3.8-flash", api_key="test-gemini-key")
            assert model == mock_instance

    @patch("travel_agent.Gemini")
    def test_get_model_gemini_pro(self, mock_gemini):
        """Should initialize Gemini Pro model when Pro choice is selected."""
        mock_instance = MagicMock()
        mock_gemini.return_value = mock_instance

        with patch("travel_agent.gemini_api_key", "test-gemini-key"):
            model = get_model("Gemini Pro")
            mock_gemini.assert_called_once()
            call_kwargs = mock_gemini.call_args[1]
            assert "pro" in call_kwargs["id"].lower()
            assert call_kwargs["api_key"] == "test-gemini-key"

    @patch("travel_agent.st.stop")
    @patch("travel_agent.st.error")
    def test_get_model_gemini_missing_key(self, mock_error, mock_stop):
        """Should display an error and stop if Gemini API key is missing."""
        with patch("travel_agent.gemini_api_key", None):
            get_model("Gemini Flash")
            mock_error.assert_called_once()
            mock_stop.assert_called_once()

    @patch("travel_agent.DeepSeek")
    def test_get_model_deepseek(self, mock_deepseek):
        """Should initialize DeepSeek model correctly."""
        mock_instance = MagicMock()
        mock_deepseek.return_value = mock_instance

        with patch("travel_agent.deepseek_api_key", "test-deepseek-key"):
            model = get_model("DeepSeek V4 Flash")
            mock_deepseek.assert_called_once_with(id="deepseek-v4-flash", api_key="test-deepseek-key")
            assert model == mock_instance

    @patch("travel_agent.OpenAIChat")
    def test_get_model_openai(self, mock_openai):
        """Should initialize OpenAI model correctly."""
        mock_instance = MagicMock()
        mock_openai.return_value = mock_instance

        with patch("travel_agent.openai_api_key", "test-openai-key"):
            model = get_model("GPT-4o-mini")
            mock_openai.assert_called_once_with(id="gpt-4o-mini", api_key="test-openai-key")
            assert model == mock_instance

    @patch("travel_agent.DeepSeek")
    def test_get_fallback_model_success(self, mock_deepseek):
        """Should return DeepSeek instance for fallback when DEEPSEEK_API_KEY is present."""
        from travel_agent import get_fallback_model
        mock_instance = MagicMock()
        mock_deepseek.return_value = mock_instance

        with patch("travel_agent.deepseek_api_key", "test-deepseek-key"):
            fb = get_fallback_model()
            assert fb == mock_instance
            mock_deepseek.assert_called_once()

    def test_get_fallback_model_none_when_missing(self):
        """Should return None if DEEPSEEK_API_KEY is not set."""
        from travel_agent import get_fallback_model
        with patch("travel_agent.deepseek_api_key", None):
            fb = get_fallback_model()
            assert fb is None
