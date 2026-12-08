from textwrap import dedent
from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.tools.serpapi import SerpApiTools
import streamlit as st
import re
from agno.models.ollama import Ollama
from datetime import datetime, timedelta
from utils import generate_ics_content
# Set up the Streamlit app
CSS_STYLE = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

    .stApp {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
    }

    /* Hero Section Card */
    .hero-container {
        background: linear-gradient(135deg, #0f766e 0%, #14b8a6 50%, #2dd4bf 100%);
        padding: 2.5rem 2rem;
        border-radius: 18px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 10px 25px -5px rgba(20, 184, 166, 0.3);
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .hero-container::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0; bottom: 0;
        background: radial-gradient(circle at top right, rgba(255, 255, 255, 0.15), transparent 60%);
        pointer-events: none;
    }
    .hero-title {
        color: #ffffff !important;
        font-size: 2.8rem !important;
        font-weight: 800 !important;
        margin-bottom: 0.5rem !important;
        letter-spacing: -0.02em !important;
        text-shadow: 0 2px 4px rgba(0, 0, 0, 0.15);
    }
    .hero-subtitle {
        color: #ccfbf1 !important;
        font-size: 1.25rem !important;
        font-weight: 400 !important;
        max-width: 650px;
        margin: 0 auto !important;
        text-shadow: 0 1px 2px rgba(0, 0, 0, 0.08);
    }

    /* Day Plan Styled Card */
    .day-card {
        background: var(--background-color);
        border: 1px solid rgba(128, 128, 128, 0.15);
        border-radius: 14px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.02);
        transition: border-color 0.2s ease;
    }
    .day-card:hover {
        border-color: rgba(20, 184, 166, 0.2);
    }
    .day-header {
        border-bottom: 1px solid rgba(128, 128, 128, 0.15);
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .day-number-badge {
        background: linear-gradient(90deg, #14b8a6 0%, #0f766e 100%);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.9rem;
        box-shadow: 0 2px 4px rgba(20, 184, 166, 0.2);
    }
    .day-title-text {
        font-size: 1.45rem;
        font-weight: 700;
        color: var(--text-color);
        margin: 0;
    }
    
    /* Button overrides */
    div.stButton > button {
        background: linear-gradient(90deg, #14b8a6 0%, #0f766e 100%);
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 1.5rem !important;
        font-weight: 600 !important;
        transition: all 0.25s ease !important;
        box-shadow: 0 4px 6px rgba(20, 184, 166, 0.15) !important;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #0d9488 0%, #115e59 100%) !important;
        transform: translateY(-1px);
        box-shadow: 0 6px 12px rgba(20, 184, 166, 0.25) !important;
    }
</style>
"""

st.markdown(CSS_STYLE, unsafe_allow_html=True)

st.markdown("""
<div class="hero-container">
    <div class="hero-title">🏔️ Local Llama-3 Travel Planner</div>
    <div class="hero-subtitle">Plan custom journeys locally using Ollama Llama-3.2 and SerpAPI.</div>
</div>
""", unsafe_allow_html=True)

# Initialize session state to store the generated itinerary
if 'itinerary' not in st.session_state:
    st.session_state.itinerary = None

# Get SerpAPI key from the user
serp_api_key = st.text_input("Enter Serp API Key for Search functionality (Optional)", type="password")

# Configure tools and instructions based on the availability of SerpAPI key
researcher_tools = [SerpApiTools(api_key=serp_api_key)] if serp_api_key else []
researcher_instructions = [
    "Given a travel destination and the number of days the user wants to travel for, first generate a list of 3 search terms related to that destination and the number of days.",
]
if serp_api_key:
    researcher_instructions.extend([
        "For each search term, `search_google` and analyze the results.",
        "From the results of all searches, return the 10 most relevant results to the user's preferences.",
    ])
else:
    researcher_instructions.extend([
        "Since search is not available, use your internal training knowledge to identify the 10 most relevant recommendations for the destination and duration.",
    ])
researcher_instructions.append("Remember: the quality of the results is important.")

researcher = Agent(
    name="Researcher",
    role="Searches for travel destinations, activities, and accommodations based on user preferences",
    model=Ollama(id="llama3.2"),
    description=dedent(
        """\
    You are a world-class travel researcher. Given a travel destination and the number of days the user wants to travel for,
    recommend relevant travel activities and accommodations.
    """
    ),
    instructions=researcher_instructions,
    tools=researcher_tools,
    add_datetime_to_context=True,
)

planner = Agent(
    name="Planner",
    role="Generates a draft itinerary based on user preferences and research results",
    model=Ollama(id="llama3.2"),
    description=dedent(
        """\
    You are a senior travel planner. Given a travel destination, the number of days the user wants to travel for, and a list of research results,
    your goal is to generate a draft itinerary that meets the user's needs and preferences.
    """
    ),
    instructions=[
        "Given a travel destination, the number of days the user wants to travel for, and a list of research results, generate a draft itinerary that includes suggested activities and accommodations.",
        "Ensure the itinerary is well-structured, informative, and engaging.",
        "Ensure you provide a nuanced and balanced itinerary, quoting facts where possible.",
        "Remember: the quality of the itinerary is important.",
        "Focus on clarity, coherence, and overall quality.",
        "Never make up facts or plagiarize. Always provide proper attribution.",
    ],
    add_datetime_to_context=True,
)

# Input fields for the user's destination and the number of days they want to travel for
destination = st.text_input("Where do you want to go?")
num_days = st.number_input("How many days do you want to travel for?", min_value=1, max_value=30, value=7)

if st.button("Generate Itinerary"):
    if not destination:
        st.warning("Please enter a destination.")
    else:
        with st.spinner("Researching your destination..."):
            try:
                research_response: RunOutput = researcher.run(f"Research {destination} for a {num_days} day trip", stream=False)
                st.write("✅ Research completed")
            except Exception as e:
                st.error(f"🚨 Failed to connect to Ollama or run Researcher: {e}. Please ensure Ollama is running and Llama-3.2 is installed.")
                st.stop()

        with st.spinner("Creating your personalized itinerary..."):
            try:
                # Pass research results to planner
                prompt = f"""
                Destination: {destination}
                Duration: {num_days} days
                Research Results: {research_response.content}

                Please create a detailed itinerary based on this research.
                """
                response: RunOutput = planner.run(prompt, stream=False)
                # Store the response in session state
                st.session_state.itinerary = response.content
            except Exception as e:
                st.error(f"🚨 Failed to run Planner: {e}")
                st.stop()

# Display results in tabs below
if st.session_state.itinerary:
    st.markdown("---")
    tab_itinerary, tab_export = st.tabs(["📅 Daily Itinerary", "📤 Export Options"])
    
    with tab_itinerary:
        day_pattern = re.compile(r'Day\s*(\d+)\b[:\s\-]+(.*?)(?=Day\s*\d+\b|$)', re.IGNORECASE | re.DOTALL)
        days = day_pattern.findall(st.session_state.itinerary)
        
        if not days:
            st.markdown(f'<div class="day-card"><div class="day-header"><span class="day-title-text">Itinerary Details</span></div><div style="font-size: 1.05rem; line-height: 1.5; opacity: 0.95;">{st.session_state.itinerary}</div></div>', unsafe_allow_html=True)
        else:
            for day_num_str, day_content in days:
                try:
                    day_num = int(day_num_str)
                except ValueError:
                    day_num = 1
                
                styled_content = day_content.strip()
                styled_content = re.sub(r'^\s*[\-\*\u2022]\s+(.*?)$', r'<div style="margin-left: 10px; margin-bottom: 5px;">• \1</div>', styled_content, flags=re.MULTILINE)
                styled_content = styled_content.replace("\n\n", "<br/><br/>")
                
                st.markdown(f"""
                <div class="day-card">
                    <div class="day-header">
                        <span class="day-title-text">Day {day_num} Plan</span>
                        <span class="day-number-badge">Day {day_num}</span>
                    </div>
                    <div style="font-size: 1.05rem; line-height: 1.5; opacity: 0.95;">
                        {styled_content}
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
    with tab_export:
        st.markdown("""
        <div class="day-card" style="text-align: center; padding: 2rem; max-width: 400px; margin: 0 auto;">
            <div style="font-size: 3rem; margin-bottom: 1rem;">📅</div>
            <h4>Sync to Calendar</h4>
            <p style="opacity:0.7; font-size:0.9rem; margin-bottom: 1.5rem;">Download an iCalendar (.ics) file to import the itinerary into Google/Apple Calendar.</p>
        </div>
        """, unsafe_allow_html=True)
        try:
            ics_content = generate_ics_content(st.session_state.itinerary)
            st.download_button(
                label="📥 Download Calendar (.ics)",
                data=ics_content,
                file_name="travel_itinerary.ics",
                mime="text/calendar",
                key="btn_ics_local_tab"
            )
        except Exception as e:
            st.error(f"🚨 Failed to generate calendar: {e}")