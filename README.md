# ✈️ TripMate AI – Travel Planner with MCP

TripMate AI is an AI-powered travel planning application that helps users plan trips using natural-language prompts. It uses a multi-agent workflow to gather airport information, hotel suggestions, weather details, and generate personalized travel itineraries.

## Features

- ✈️ Airport information using AviationStack MCP
- 🏨 Hotel research using Tavily Search
- 🌤 Weather information using OpenWeather
- 🤖 Multi-agent workflow using LangGraph
- 🗺️ AI-generated day-by-day travel itinerary
- 💬 Natural-language travel requests
- 💾 Conversation persistence using PostgreSQL
- 🌐 Web interface built with FastAPI, HTML, CSS, and JavaScript
- 📄 Export travel plans as PDF

## Tech Stack

- Python
- FastAPI
- LangGraph
- LangChain
- Groq
- MCP (Model Context Protocol)
- PostgreSQL
- Tavily API
- AviationStack API
- OpenWeather API
- HTML, CSS, JavaScript

## MCP Integrations

- **Tavily MCP:** Hotel and web research
- **AviationStack MCP:** Airport information
- **Custom Weather MCP Server:** Weather and forecast information using OpenWeather

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Manthan-Kansagara/TripMate_with_MCP.git
cd TripMate_with_MCP
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and add your API keys and database connection:

```env
DATABASE_URL=your_postgresql_connection_string
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
AVIATIONSTACK_API_KEY=your_aviationstack_api_key
OPENWEATHER_API_KEY=your_openweather_api_key
```

### 5. Run the application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:8000/
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Web application |
| GET | `/health` | API health check |
| POST | `/api/travel` | Submit a travel planning request |

## Example Request

```json
{
  "message": "Plan a 3-day trip to Tokyo with hotels and sightseeing"
}
```

## Limitations

- Flight functionality currently provides airport reference information, not confirmed live flights or ticket prices.
- Hotel suggestions are for research purposes and are not booking confirmations.
- Generated itineraries should be verified before making travel bookings.

## License

This project is licensed under the MIT License.

## Author

[Manthan Kansagara](https://github.com/Manthan-Kansagara)