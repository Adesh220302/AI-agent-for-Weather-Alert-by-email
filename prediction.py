import os
import requests
import schedule
import time
from typing import Dict, TypedDict, Union, List, Literal
import json
from datetime import datetime
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Note: API keys and model are loaded from .env at runtime by the class below.
# Do not hardcode secrets here.
llm = None  # Will be initialized in WeatherPredictionSystem.__init__()

class WeatherState(TypedDict):
    city: str
    weather_data: Dict
    disaster_type: str
    severity: str
    response: str
    messages: List[Union[SystemMessage, HumanMessage, AIMessage]]
    alerts: List[str]
    human_approved: bool
    social_media_reports: List[str]

def get_weather_data(state: WeatherState) -> Dict:
    """Fetch weather data from OpenWeatherMap API"""
    BASE_URL = "http://api.openweathermap.org/data/2.5/weather"
    API_KEY = os.getenv("API_KEY")

    request_url = f"{BASE_URL}?appid={API_KEY}&q={state['city']}"
    try:
        response = requests.get(request_url)
        response.raise_for_status()

        data = response.json()
        weather_data = {
            "weather": data.get('weather', [{}])[0].get("description", "N/A"),
            "wind_speed": data.get("wind", {}).get("speed", "N/A"),
            "cloud_cover": data.get("clouds", {}).get("all", "N/A"),
            "sea_level": data.get("main", {}).get("sea_level", "N/A"),
            "temperature": round(data.get("main", {}).get("temp", 273.15) - 273.15, 1),
            "humidity": data.get("main", {}).get("humidity", "N/A"),
            "pressure": data.get("main", {}).get("pressure", "N/A")
        }

        return {
            **state,
            "weather_data": weather_data,
            "messages": state["messages"] + [SystemMessage(content=f"Weather data fetched successfully for {state['city']}")]
        }

    except Exception as e:
        error_data = {
            "weather": "N/A",
            "wind_speed": "N/A",
            "cloud_cover": "N/A",
            "sea_level": "N/A",
            "temperature": "N/A",
            "humidity": "N/A",
            "pressure": "N/A"
        }
        return {
            **state,
            "weather_data": error_data,
            "messages": state["messages"] + [SystemMessage(content=f"Failed to fetch weather data for {state['city']}: {str(e)}")]
        }


def analyze_disaster_type(state: WeatherState) -> WeatherState:
    """Analyze weather data to identify potential disasters"""
    weather_data = state["weather_data"]
    prompt = ChatPromptTemplate.from_template(
        "Based on the following weather conditions, identify if there's a potential weather disaster.\n"
        "Weather conditions:\n"
        "- Description: {weather}\n"
        "- Wind Speed: {wind_speed} m/s\n"
        "- Temperature: {temperature}°C\n"
        "- Humidity: {humidity}%\n"
        "- Pressure: {pressure} hPa\n"
        "Categorize into one of these types: Hurricane, Flood, Heatwave, Severe Storm, Winter Storm, or No Immediate Threat"
    )

    try:
        chain = prompt | llm
        disaster_type = chain.invoke(weather_data).content
        return {
            **state,
            "disaster_type": disaster_type,
            "messages": state["messages"] + [SystemMessage(content=f"Disaster type identified: {disaster_type}")]
        }
    except Exception as e:
        return {
            **state,
            "disaster_type": "Analysis Failed",
            "messages": state["messages"] + [SystemMessage(content=f"Failed to analyze disaster type: {str(e)}")]
        }
    

def assess_severity(state: WeatherState) -> WeatherState:
    """Assess the severity of the identified weather situation"""
    weather_data = state["weather_data"]
    prompt = ChatPromptTemplate.from_template(
        "Given the weather conditions and identified disaster type '{disaster_type}', "
        "assess the severity level. Consider:\n"
        "- Weather: {weather}\n"
        "- Wind Speed: {wind_speed} m/s\n"
        "- Temperature: {temperature}°C\n"
        "Respond with either 'Critical', 'High', 'Medium', or 'Low'"
    )

    try:
        chain = prompt | llm
        severity = chain.invoke({
            **weather_data,
            "disaster_type": state["disaster_type"]
        }).content

        return {
            **state,
            "severity": severity,
            "messages": state["messages"] + [SystemMessage(content=f"Severity assessed as: {severity}")]
        }
    except Exception as e:
        return {
            **state,
            "severity": "Assessment Failed",
            "messages": state["messages"] + [SystemMessage(content=f"Failed to assess severity: {str(e)}")]
        }
    
def emergency_response(state: WeatherState) -> WeatherState:
    """Generate emergency response plan"""
    prompt = ChatPromptTemplate.from_template(
        "Create an emergency response plan for a {disaster_type} situation "
        "with {severity} severity level in {city}. Include immediate actions needed."
    )
    try:
        chain = prompt | llm
        response = chain.invoke({
            "disaster_type": state["disaster_type"],
            "severity": state["severity"],
            "city": state["city"]
        }).content

        return {
            **state,
            "response": response,
            "messages": state["messages"] + [SystemMessage(content="Emergency response plan generated")]
        }
    except Exception as e:
        return {
            **state,
            "response": "Failed to generate response plan",
            "messages": state["messages"] + [SystemMessage(content=f"Failed to generate emergency response: {str(e)}")]
        }

def civil_defense_response(state: WeatherState) -> WeatherState:
    """Generate civil defense response plan"""
    prompt = ChatPromptTemplate.from_template(
        "Create a civil defense response plan for a {disaster_type} situation "
        "with {severity} severity level in {city}. Focus on public safety measures."
    )
    try:
        chain = prompt | llm
        response = chain.invoke({
            "disaster_type": state["disaster_type"],
            "severity": state["severity"],
            "city": state["city"]
        }).content

        return {
            **state,
            "response": response,
            "messages": state["messages"] + [SystemMessage(content="Civil defense response plan generated")]
        }
    except Exception as e:
        return {
            **state,
            "response": "Failed to generate response plan",
            "messages": state["messages"] + [SystemMessage(content=f"Failed to generate civil defense response: {str(e)}")]
        }
    

def public_works_response(state: WeatherState) -> WeatherState:
    """Generate public works response plan"""
    prompt = ChatPromptTemplate.from_template(
        "Create a public works response plan for a {disaster_type} situation "
        "with {severity} severity level in {city}. Focus on infrastructure protection."
    )
    try:
        chain = prompt | llm
        response = chain.invoke({
            "disaster_type": state["disaster_type"],
            "severity": state["severity"],
            "city": state["city"]
        }).content

        return {
            **state,
            "response": response,
            "messages": state["messages"] + [SystemMessage(content="Public works response plan generated")]
        }
    except Exception as e:
        return {
            **state,
            "response": "Failed to generate response plan",
            "messages": state["messages"] + [SystemMessage(content=f"Failed to generate public works response: {str(e)}")]
        }
    
def data_logging(state: WeatherState) -> WeatherState:
    """Log weather data, disaster analysis, and response to a file."""
    log_data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "city": state["city"],
        "weather_data": state["weather_data"],
        "disaster_type": state["disaster_type"],
        "severity": state["severity"],
        "response": state["response"],
    }

    try:
        with open("disaster_log.txt", "a") as log_file:
            log_file.write(json.dumps(log_data) + "\n")

        return {
            **state,
            "messages": state["messages"] + [SystemMessage(content="Data logged successfully")]
        }
    except Exception as e:
        return {
            **state,
            "messages": state["messages"] + [SystemMessage(content=f"Failed to log data: {str(e)}")]
        }
    
def get_human_verification(state: WeatherState) -> WeatherState:
    """Get human verification for low/medium severity alerts"""
    severity = state["severity"].strip().lower()

    if severity in ["low", "medium"]:
        print("\n" + "="*50)
        print(f"Low/Medium severity alert for {state['city']} requires human approval:")
        print(f"Disaster Type: {state['disaster_type']}")
        print(f"Current Weather: {state['weather_data']['weather']}")
        print(f"Temperature: {state['weather_data']['temperature']}°C")
        print(f"Wind Speed: {state['weather_data']['wind_speed']} m/s")
        print(f"Severity: {state['severity']}")
        print(f"Response Plan: {state['response']}")
        print("\nType 'y' to approve sending alert or 'n' to reject (waiting for input):")
        print("="*50)

        # Block and wait for input
        while True:
            try:
                user_input = input().lower().strip()
                if user_input in ['y', 'n']:
                    approved = user_input == 'y'
                    print(f"Human verification result: {'Approved' if approved else 'Rejected'}")
                    break
                else:
                    print("Please enter 'y' for yes or 'n' for no:")
            except Exception as e:
                print(f"Error reading input: {str(e)}")
                print("Please try again with 'y' or 'n':")

        return {
            **state,
            "human_approved": approved,
            "messages": state["messages"] + [
                SystemMessage(content=f"Human verification: {'Approved' if approved else 'Rejected'}")
            ]
        }
    else:
        # Auto-approve for high/critical severity
        return {
            **state,
            "human_approved": True,
            "messages": state["messages"] + [
                SystemMessage(content=f"Auto-approved {severity} severity alert")
            ]
        }
    
def send_email_alert(state: WeatherState) -> WeatherState:
    """Send weather alert email"""
    sender_email = os.getenv("SENDER_EMAIL")
    receiver_email = os.getenv("RECEIVER_EMAIL")
    password = os.getenv("EMAIL_PASSWORD")

    msg = MIMEMultipart()
    msg['From'] = sender_email
    msg['To'] = receiver_email
    msg['Subject'] = f"Weather Alert: {state['severity']} severity weather event in {state['city']}"

    body = format_weather_email(state)
    msg.attach(MIMEText(body, 'plain'))

    try:
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(sender_email, password)
        text = msg.as_string()
        server.sendmail(sender_email, receiver_email, text)
        server.quit()

        # Add confirmation message
        severity = state["severity"].strip().lower()
        if severity in ["low", "medium"]:
            print(f"\nVerification was approved by human, Email sent to {receiver_email} successfully")
        else:
            print("\nEmail sent successfully for high severity alert")

        return {
            **state,
            "messages": state["messages"] + [SystemMessage(content=f"Successfully sent weather alert email for {state['city']}")],
            "alerts": state["alerts"] + [f"Email alert sent: {datetime.now()}"]
        }

    except Exception as e:
        return {
            **state,
            "messages": state["messages"] + [SystemMessage(content=f"Failed to send email alert: {str(e)}")]
        }
    
def handle_no_approval(state: WeatherState) -> WeatherState:
    """Handle cases where human verification was rejected"""
    print("\nVerification was not approved by human, Email not sent")

    message = (
        f"Alert not sent for {state['city']} - "
        f"Weather severity level '{state['severity']}' was deemed non-critical "
        f"by human operator and verification was rejected."
    )
    return {
        **state,
        "messages": state["messages"] + [SystemMessage(content=message)]
    }
     

def route_response(state: WeatherState) -> Literal["emergency_response", "send_email_alert", "civil_defense_response", "public_works_response"]:
    """Route to appropriate department based on disaster type and severity"""
    disaster = state["disaster_type"].strip().lower()
    severity = state["severity"].strip().lower()

    if severity in ["critical", "high"]:
        return "emergency_response"
    elif "flood" in disaster or "storm" in disaster:
        return "public_works_response"
    else:
        return "civil_defense_response"
    

def verify_approval_router(state: WeatherState) -> Literal["send_email_alert", "handle_no_approval"]:
    """Route based on human approval decision"""
    return "send_email_alert" if state['human_approved'] else "handle_no_approval"


def format_weather_email(state: WeatherState) -> str:
    """Format weather data and severity assessment into an email message"""
    weather_data = state["weather_data"]

    email_content = f"""
Weather Alert for {state['city']}

Disaster Type: {state['disaster_type']}
Severity Level: {state['severity']}

Current Weather Conditions:
- Weather Description: {weather_data['weather']}
- Temperature: {weather_data['temperature']}C
- Wind Speed: {weather_data['wind_speed']} m/s
- Humidity: {weather_data['humidity']}%
- Pressure: {weather_data['pressure']} hPa
- Cloud Cover: {weather_data['cloud_cover']}%

Response Plan:
{state['response']}

This is an automated weather alert generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

    if state['severity'].lower() in ['low', 'medium']:
        email_content += "\nNote: This low/medium severity alert has been verified by a human operator."

    return email_content
     
class WeatherPredictionSystem:
    """Single-class orchestrator that builds and runs the weather workflow using .env config."""

    def _load_env_file(self, path: str = ".env") -> None:
        """Minimal .env loader (no external deps)."""
        try:
            if not os.path.exists(path):
                return
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, val = line.split("=", 1)
                    key = key.strip()
                    val = val.strip().strip("'").strip('"')
                    if key and key not in os.environ:
                        os.environ[key] = val
        except Exception:
            # Ignore .env errors silently
            pass

    def __init__(self, *, model: str = "gemini-1.5-flash", log_file: str = "disaster_log.txt") -> None:
        # Load environment from .env
        self._load_env_file()

        # Map alternate OpenWeather env var names for compatibility
        if not os.getenv("API_KEY") and os.getenv("W_API_KEY"):
            os.environ["API_KEY"] = os.getenv("W_API_KEY", "")
        if not os.getenv("API_KEY") and os.getenv("OPENWEATHER_API_KEY"):
            os.environ["API_KEY"] = os.getenv("OPENWEATHER_API_KEY", "")

        # Initialize LLM for this instance and also set global for legacy, top-level functions
        global llm
        self.llm = ChatGoogleGenerativeAI(model=model)
        llm = self.llm

        self.log_file = log_file
        self.app = self._build_workflow()

    # --------------------------- Workflow nodes (methods) --------------------------- #
    def get_weather_data(self, state: WeatherState) -> WeatherState:
        """Fetch weather data from OpenWeatherMap API"""
        base_url = "http://api.openweathermap.org/data/2.5/weather"
        api_key = os.getenv("API_KEY")
        request_url = f"{base_url}?appid={api_key}&q={state['city']}"
        try:
            response = requests.get(request_url)
            response.raise_for_status()
            data = response.json()
            weather_data = {
                "weather": data.get('weather', [{}])[0].get("description", "N/A"),
                "wind_speed": data.get("wind", {}).get("speed", "N/A"),
                "cloud_cover": data.get("clouds", {}).get("all", "N/A"),
                "sea_level": data.get("main", {}).get("sea_level", "N/A"),
                "temperature": round(data.get("main", {}).get("temp", 273.15) - 273.15, 1),
                "humidity": data.get("main", {}).get("humidity", "N/A"),
                "pressure": data.get("main", {}).get("pressure", "N/A"),
            }
            return {**state, "weather_data": weather_data, "messages": state["messages"] + [SystemMessage(content=f"Weather data fetched successfully for {state['city']}")]} 
        except Exception as e:
            error_data = {k: "N/A" for k in ["weather", "wind_speed", "cloud_cover", "sea_level", "temperature", "humidity", "pressure"]}
            return {**state, "weather_data": error_data, "messages": state["messages"] + [SystemMessage(content=f"Failed to fetch weather data for {state['city']}: {str(e)}")]}

    def analyze_disaster_type(self, state: WeatherState) -> WeatherState:
        """Analyze weather data to identify potential disasters"""
        weather_data = state["weather_data"]
        prompt = ChatPromptTemplate.from_template(
            "Based on the following weather conditions, identify if there's a potential weather disaster.\n"
            "Weather conditions:\n"
            "- Description: {weather}\n"
            "- Wind Speed: {wind_speed} m/s\n"
            "- Temperature: {temperature}°C\n"
            "- Humidity: {humidity}%\n"
            "- Pressure: {pressure} hPa\n"
            "Categorize into one of these types: Hurricane, Flood, Heatwave, Severe Storm, Winter Storm, or No Immediate Threat"
        )
        try:
            chain = prompt | self.llm
            disaster_type = chain.invoke(weather_data).content
            return {**state, "disaster_type": disaster_type, "messages": state["messages"] + [SystemMessage(content=f"Disaster type identified: {disaster_type}")]} 
        except Exception as e:
            return {**state, "disaster_type": "Analysis Failed", "messages": state["messages"] + [SystemMessage(content=f"Failed to analyze disaster type: {str(e)}")]} 

    def assess_severity(self, state: WeatherState) -> WeatherState:
        """Assess the severity of the identified weather situation"""
        weather_data = state["weather_data"]
        prompt = ChatPromptTemplate.from_template(
            "Given the weather conditions and identified disaster type '{disaster_type}', assess the severity level. Consider:\n"
            "- Weather: {weather}\n"
            "- Wind Speed: {wind_speed} m/s\n"
            "- Temperature: {temperature}°C\n"
            "Respond with either 'Critical', 'High', 'Medium', or 'Low'"
        )
        try:
            chain = prompt | self.llm
            severity = chain.invoke({**weather_data, "disaster_type": state["disaster_type"]}).content
            return {**state, "severity": severity, "messages": state["messages"] + [SystemMessage(content=f"Severity assessed as: {severity}")]} 
        except Exception as e:
            return {**state, "severity": "Assessment Failed", "messages": state["messages"] + [SystemMessage(content=f"Failed to assess severity: {str(e)}")]}

    def emergency_response(self, state: WeatherState) -> WeatherState:
        """Generate emergency response plan"""
        prompt = ChatPromptTemplate.from_template(
            "Create an emergency response plan for a {disaster_type} situation with {severity} severity level in {city}. Include immediate actions needed."
        )
        try:
            chain = prompt | self.llm
            response = chain.invoke({"disaster_type": state["disaster_type"], "severity": state["severity"], "city": state["city"]}).content
            return {**state, "response": response, "messages": state["messages"] + [SystemMessage(content="Emergency response plan generated")]} 
        except Exception as e:
            return {**state, "response": "Failed to generate response plan", "messages": state["messages"] + [SystemMessage(content=f"Failed to generate emergency response: {str(e)}")]} 

    def civil_defense_response(self, state: WeatherState) -> WeatherState:
        """Generate civil defense response plan"""
        prompt = ChatPromptTemplate.from_template(
            "Create a civil defense response plan for a {disaster_type} situation with {severity} severity level in {city}. Focus on public safety measures."
        )
        try:
            chain = prompt | self.llm
            response = chain.invoke({"disaster_type": state["disaster_type"], "severity": state["severity"], "city": state["city"]}).content
            return {**state, "response": response, "messages": state["messages"] + [SystemMessage(content="Civil defense response plan generated")]} 
        except Exception as e:
            return {**state, "response": "Failed to generate response plan", "messages": state["messages"] + [SystemMessage(content=f"Failed to generate civil defense response: {str(e)}")]}

    def public_works_response(self, state: WeatherState) -> WeatherState:
        """Generate public works response plan"""
        prompt = ChatPromptTemplate.from_template(
            "Create a public works response plan for a {disaster_type} situation with {severity} severity level in {city}. Focus on infrastructure protection."
        )
        try:
            chain = prompt | self.llm
            response = chain.invoke({"disaster_type": state["disaster_type"], "severity": state["severity"], "city": state["city"]}).content
            return {**state, "response": response, "messages": state["messages"] + [SystemMessage(content="Public works response plan generated")]} 
        except Exception as e:
            return {**state, "response": "Failed to generate response plan", "messages": state["messages"] + [SystemMessage(content=f"Failed to generate public works response: {str(e)}")]}

    def data_logging(self, state: WeatherState) -> WeatherState:
        """Log weather data, disaster analysis, and response to a file."""
        log_data = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "city": state["city"],
            "weather_data": state["weather_data"],
            "disaster_type": state["disaster_type"],
            "severity": state["severity"],
            "response": state["response"],
        }
        try:
            with open(self.log_file, "a", encoding="utf-8") as log_file:
                log_file.write(json.dumps(log_data) + "\n")
            return {**state, "messages": state["messages"] + [SystemMessage(content="Data logged successfully")]} 
        except Exception as e:
            return {**state, "messages": state["messages"] + [SystemMessage(content=f"Failed to log data: {str(e)}")]} 

    def get_human_verification(self, state: WeatherState) -> WeatherState:
        """Get human verification for low/medium severity alerts"""
        severity = state["severity"].strip().lower()
        if severity in ["low", "medium"]:
            print("\n" + "=" * 50)
            print(f"Low/Medium severity alert for {state['city']} requires human approval:")
            print(f"Disaster Type: {state['disaster_type']}")
            print(f"Current Weather: {state['weather_data']['weather']}")
            print(f"Temperature: {state['weather_data']['temperature']}°C")
            print(f"Wind Speed: {state['weather_data']['wind_speed']} m/s")
            print(f"Severity: {state['severity']}")
            print(f"Response Plan: {state['response']}")
            print("\nType 'y' to approve sending alert or 'n' to reject (waiting for input):")
            print("=" * 50)
            while True:
                try:
                    user_input = input().lower().strip()
                    if user_input in ['y', 'n']:
                        approved = user_input == 'y'
                        print(f"Human verification result: {'Approved' if approved else 'Rejected'}")
                        break
                    else:
                        print("Please enter 'y' for yes or 'n' for no:")
                except Exception as e:
                    print(f"Error reading input: {str(e)}")
                    print("Please try again with 'y' or 'n':")
            return {**state, "human_approved": approved, "messages": state["messages"] + [SystemMessage(content=f"Human verification: {'Approved' if approved else 'Rejected'}")]} 
        else:
            return {**state, "human_approved": True, "messages": state["messages"] + [SystemMessage(content=f"Auto-approved {severity} severity alert")]} 

    def send_email_alert(self, state: WeatherState) -> WeatherState:
        """Send weather alert email"""
        sender_email = os.getenv("SENDER_EMAIL")
        receiver_email = os.getenv("RECEIVER_EMAIL")
        password = os.getenv("EMAIL_PASSWORD")
        msg = MIMEMultipart()
        msg['From'] = sender_email or ""
        msg['To'] = receiver_email or ""
        msg['Subject'] = f"Weather Alert: {state['severity']} severity weather event in {state['city']}"
        body = self.format_weather_email(state)
        msg.attach(MIMEText(body, 'plain'))
        try:
            server = smtplib.SMTP("smtp.gmail.com", 587)
            server.starttls()
            if sender_email and password:
                server.login(sender_email, password)
            text = msg.as_string()
            if sender_email and receiver_email:
                server.sendmail(sender_email, receiver_email, text)
            server.quit()
            sev = state["severity"].strip().lower()
            if sev in ["low", "medium"]:
                print(f"\nVerification was approved by human, Email sent to {receiver_email} successfully")
            else:
                print("\nEmail sent successfully for high severity alert")
            return {**state, "messages": state["messages"] + [SystemMessage(content=f"Successfully sent weather alert email for {state['city']}")], "alerts": state["alerts"] + [f"Email alert sent: {datetime.now()}"]}
        except Exception as e:
            return {**state, "messages": state["messages"] + [SystemMessage(content=f"Failed to send email alert: {str(e)}")]} 

    def handle_no_approval(self, state: WeatherState) -> WeatherState:
        """Handle cases where human verification was rejected"""
        print("\nVerification was not approved by human, Email not sent")
        message = (
            f"Alert not sent for {state['city']} - "
            f"Weather severity level '{state['severity']}' was deemed non-critical "
            f"by human operator and verification was rejected."
        )
        return {**state, "messages": state["messages"] + [SystemMessage(content=message)]}

    def route_response(self, state: WeatherState) -> Literal["emergency_response", "civil_defense_response", "public_works_response"]:
        """Route to appropriate department based on disaster type and severity"""
        disaster = state["disaster_type"].strip().lower()
        severity = state["severity"].strip().lower()
        if severity in ["critical", "high"]:
            return "emergency_response"
        elif "flood" in disaster or "storm" in disaster:
            return "public_works_response"
        else:
            return "civil_defense_response"

    def verify_approval_router(self, state: WeatherState) -> Literal["send_email_alert", "handle_no_approval"]:
        """Route based on human approval decision"""
        return "send_email_alert" if state["human_approved"] else "handle_no_approval"

    def format_weather_email(self, state: WeatherState) -> str:
        """Format weather data and severity assessment into an email message"""
        weather_data = state["weather_data"]
        email_content = f"""
Weather Alert for {state['city']}

Disaster Type: {state['disaster_type']}
Severity Level: {state['severity']}

Current Weather Conditions:
- Weather Description: {weather_data['weather']}
- Temperature: {weather_data['temperature']}C
- Wind Speed: {weather_data['wind_speed']} m/s
- Humidity: {weather_data['humidity']}%
- Pressure: {weather_data['pressure']} hPa
- Cloud Cover: {weather_data['cloud_cover']}%

Response Plan:
{state['response']}

This is an automated weather alert generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        if state["severity"].lower() in ["low", "medium"]:
            email_content += "\nNote: This low/medium severity alert has been verified by a human operator."
        return email_content

    def _build_workflow(self):
        workflow = StateGraph(WeatherState)
        # Nodes (use class methods)
        workflow.add_node("get_weather", self.get_weather_data)
        workflow.add_node("analyze_disaster", self.analyze_disaster_type)
        workflow.add_node("assess_severity", self.assess_severity)
        workflow.add_node("data_logging", self.data_logging)
        workflow.add_node("emergency_response", self.emergency_response)
        workflow.add_node("civil_defense_response", self.civil_defense_response)
        workflow.add_node("public_works_response", self.public_works_response)
        workflow.add_node("get_human_verification", self.get_human_verification)
        workflow.add_node("send_email_alert", self.send_email_alert)
        workflow.add_node("handle_no_approval", self.handle_no_approval)

        # Edges
        workflow.add_edge("get_weather", "analyze_disaster")
        workflow.add_edge("analyze_disaster", "assess_severity")
        workflow.add_edge("assess_severity", "data_logging")
        workflow.add_conditional_edges("data_logging", self.route_response)
        workflow.add_edge("civil_defense_response", "get_human_verification")
        workflow.add_edge("public_works_response", "get_human_verification")
        workflow.add_conditional_edges("get_human_verification", self.verify_approval_router)
        workflow.add_edge("emergency_response", "send_email_alert")
        workflow.add_edge("send_email_alert", END)
        workflow.add_edge("handle_no_approval", END)
        workflow.set_entry_point("get_weather")
        return workflow.compile()

    def run(self, city: str) -> WeatherState:
        initial_state: WeatherState = {
            "city": city,
            "weather_data": {},
            "disaster_type": "",
            "severity": "",
            "response": "",
            "messages": [],
            "alerts": [],
            "social_media_reports": [],
            "human_approved": False,
        }
        try:
            result = self.app.invoke(initial_state)
            print(f"Completed weather check for {city}")
            return result
        except Exception as e:
            print(f"Error running weather emergency system: {str(e)}")
            return initial_state

    def start_scheduler(self, cities: List[str], interval_minutes: int = 1) -> None:
        def scheduled_check():
            print(f"\nStarting scheduled check at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            for city in cities:
                try:
                    print(f"\nChecking weather conditions for {city}...")
                    self.run(city)
                    time.sleep(2)
                except Exception as e:
                    print(f"Error checking {city}: {str(e)}")

        schedule.every(interval_minutes).minutes.do(scheduled_check)
        print("Weather Emergency Response System started.")
        print(f"Monitoring scheduled every {interval_minutes} minute(s).")

        while True:
            try:
                schedule.run_pending()
                time.sleep(1)
            except KeyboardInterrupt:
                print("\nShutting down Weather Emergency Response System...")
                break
            except Exception as e:
                print(f"Error in main loop: {str(e)}")
                time.sleep(1)


if __name__ == "__main__":
    # Instantiate the class which loads .env and configures the system
    system = WeatherPredictionSystem()

    # Example: run once
    result = system.run("Mumbai")
    print(result["severity"], result["disaster_type"])

    # Or schedule periodic checks (uncomment to use)
    # system.start_scheduler(["London", "karachi"], interval_minutes=1)