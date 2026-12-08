"""
pytest configuration: mocks streamlit before travel_agent is imported,
so the Streamlit top-level code doesn't crash outside a Streamlit runtime.
"""

import sys
from unittest.mock import MagicMock

# ---------------------------------------------------------------
# Mock `streamlit` before any test module imports travel_agent.
# This prevents the st.set_page_config / st.title / etc. calls
# that run at module-import time from raising errors.
# ---------------------------------------------------------------
_mock_st = MagicMock()
_mock_st.cache_data = lambda func=None, **kwargs: func if func else (lambda f: f)
_mock_st.session_state = MagicMock()
_mock_st.session_state.get = MagicMock(return_value=None)
_mock_st.columns = MagicMock(return_value=(MagicMock(), MagicMock(), MagicMock()))
_mock_st.markdown = MagicMock()

# Context-manager support for "with colX:" and "with st.status(...):"
_mock_st.status.return_value.__enter__.return_value = MagicMock()
_mock_st.status.return_value.__exit__ = MagicMock(return_value=None)

# Return concrete values for input widgets so the top-level module code
# (which runs during import) doesn't iterate over MagicMock objects.
_mock_st.text_area    = MagicMock(return_value="")
_mock_st.text_input   = MagicMock(return_value="Test City")
_mock_st.slider       = MagicMock(return_value=8)
_mock_st.selectbox    = MagicMock(return_value="Self-Drive Car")
_mock_st.number_input = MagicMock(return_value=96.5)
_mock_st.checkbox     = MagicMock(return_value=False)

sys.modules["streamlit"] = _mock_st

# ---------------------------------------------------------------
# Also mock dotenv so it doesn't actually look for a .env file.
# ---------------------------------------------------------------
import dotenv
dotenv.load_dotenv = MagicMock(return_value=True)

# ---------------------------------------------------------------
# Set required env vars so the module-level API-key checks pass
# ---------------------------------------------------------------
import os
os.environ.setdefault("OPENAI_API_KEY",  "test-openai-key")
os.environ.setdefault("SERP_API_KEY",   "test-serp-key")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")
os.environ.setdefault("DEEPSEEK_API_KEY", "test-deepseek-key")

import pytest
from app import create_app
from app.config import TestingConfig

@pytest.fixture
def app():
    app = create_app(TestingConfig)
    return app

@pytest.fixture
def client(app):
    return app.test_client()
