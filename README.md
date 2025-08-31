# AI-agent-for-Weather-Alert-by-email
# Weather Prediction & Emergency Response (prediction.py)

A single-class, environment-driven weather emergency workflow built on LangGraph, LangChain (Gemini), and OpenWeatherMap. It fetches live weather, classifies potential disasters, assesses severity, generates response plans, logs results, and optionally emails alerts.

## What it is
- __Single-class orchestrator__: `WeatherPredictionSystem` encapsulates config, nodes, routing, and execution.
- __State machine__: Implemented with `langgraph.StateGraph`, each step is a class method.
- __Config via .env__: No hardcoded secrets; loads environment at runtime.

## Requirements
- __Python__: 3.9+
- __Packages__: `langgraph`, `langchain`, `langchain-google-genai`, `requests`, `schedule`

Install quickly:
```bash
pip install langgraph langchain langchain-google-genai requests schedule
```

## Environment variables (.env)
`prediction.py` loads `.env` on startup and maps common aliases.
- __GOOGLE_API_KEY__: Google Gemini API key
- __API_KEY__: OpenWeatherMap API key (aliases: `W_API_KEY`, `OPENWEATHER_API_KEY`)
- __SENDER_EMAIL__: Sender address for SMTP (e.g., Gmail)
- __RECEIVER_EMAIL__: Recipient address
- __EMAIL_PASSWORD__: SMTP password (for Gmail, use an App Password)

Example `.env` (place in project root):
```env
GOOGLE_API_KEY=your_google_api_key
W_API_KEY=your_openweather_api_key
SENDER_EMAIL=you@gmail.com
RECEIVER_EMAIL=recipient@example.com
EMAIL_PASSWORD=your_app_password
```

## How it works
- __State__: `WeatherState` includes `city`, `weather_data`, `disaster_type`, `severity`, `response`, `messages`, `alerts`, `human_approved`, `social_media_reports`.
- __Workflow graph__ (simplified):
  - `get_weather` → `analyze_disaster` → `assess_severity` → `data_logging` → route:
    - `emergency_response` → `send_email_alert` → END (High/Critical)
    - `public_works_response` → `get_human_verification` → (send/skip)
    - `civil_defense_response` → `get_human_verification` → (send/skip)
  - `verify_approval_router` decides `send_email_alert` vs `handle_no_approval` for Low/Medium.

## Quick start
Run once (defaults to city "Mumbai" in `__main__`):
```bash
python prediction.py
```
Or use it programmatically:
```python
from prediction import WeatherPredictionSystem

system = WeatherPredictionSystem()  # loads .env automatically
result = system.run("Mumbai")
print(result["severity"], result["disaster_type"])
```
Schedule periodic checks:
```python
system.start_scheduler(["Mumbai", "London"], interval_minutes=1)
```

## Config options
- __Model__: pass a Gemini model to the constructor, e.g. `WeatherPredictionSystem(model="gemini-1.5-pro")`.
- __Logs__: appends JSON lines to `disaster_log.txt`.
- __Email__: uses Gmail SMTP (`smtp.gmail.com:587`). For Gmail, enable 2FA and create an App Password.

## Troubleshooting
- __OpenWeather errors (401/404)__: verify `API_KEY` (or aliases) and city name.
- __Gemini auth error__: ensure `GOOGLE_API_KEY` is set and valid.
- __SMTP auth error__: use an App Password; ensure `SENDER_EMAIL`, `RECEIVER_EMAIL`, `EMAIL_PASSWORD` are set.
- __No email on Low/Medium__: a human approval prompt appears in the console; approve with `y`.

## Notes
- Secrets must not be committed; keep them in `.env`.
- `main.py` contains an alternate/legacy runner; `prediction.py` is the primary, class-based implementation.
