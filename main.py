import os
import json
import sqlite3
from datetime import datetime
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Load API key from .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key or api_key == "your_actual_api_key_here":
    raise ValueError("Please add your real GEMINI_API_KEY inside the .env file!")

client = genai.Client(api_key=api_key)

# 2. Initialize a local SQLite database to store processed tickets
def init_db():
    conn = sqlite3.connect("tickets.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS support_tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_name TEXT,
            category TEXT,
            urgency TEXT,
            summary TEXT,
            suggested_reply TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

# 3. Simulated automation action (Agent-style conditional routing)
def escalate_urgent_ticket(customer_name: str, summary: str):
    """Simulates alerting an operations manager for High urgency tickets."""
    print(f"\n[AUTOMATION TRIGGERED] Escalating urgent ticket for {customer_name}!")
    print(f"   Alert sent to Ops Team: '{summary}'\n")

# 4. Core AI Extraction & Classification Function
def analyze_message(raw_message: str) -> dict:
    prompt = f"""
    You are an AI operations assistant for a business. 
    Analyze the incoming customer message below and extract structured details.
    
    Rules:
    - category must be one of: Billing, Technical Support, Sales Inquiry, General
    - urgency must be one of: Low, Medium, High
    - Keep summary under 15 words.
    - Write a polite, helpful suggested_reply.

    Return ONLY valid JSON with these exact keys:
    "customer_name", "category", "urgency", "summary", "suggested_reply"

    Customer Message:
    \"\"\"{raw_message}\"\"\"
    """

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json"
        ),
    )

    return json.loads(response.text)

# 5. Save structured result to database
def save_ticket(ticket_data: dict):
    conn = sqlite3.connect("tickets.db")
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO support_tickets (customer_name, category, urgency, summary, suggested_reply, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        ticket_data.get("customer_name", "Unknown"),
        ticket_data.get("category", "General"),
        ticket_data.get("urgency", "Low"),
        ticket_data.get("summary", ""),
        ticket_data.get("suggested_reply", ""),
        datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()

# 6. Main Workflow Runner
def run_workflow(incoming_messages: list[str]):
    init_db()
    print("Starting AI Triage Workflow...\n" + "-" * 45)

    for idx, msg in enumerate(incoming_messages, start=1):
        print(f"Processing Message #{idx}...")
        try:
            structured_data = analyze_message(msg)
            save_ticket(structured_data)

            print(f"  Customer : {structured_data['customer_name']}")
            print(f"  Category : {structured_data['category']} | Urgency: {structured_data['urgency']}")
            print(f"  Summary  : {structured_data['summary']}")
            print(f"  Reply    : {structured_data['suggested_reply']}")

            if structured_data.get("urgency") == "High":
                escalate_urgent_ticket(
                    structured_data["customer_name"],
                    structured_data["summary"]
                )
            print("-" * 45)

        except Exception as e:
            print(f"  [ERROR] Failed to process message #{idx}: {e}")

if __name__ == "__main__":
    sample_messages = [
        "Hi, I'm Chinedu. My payment went through twice this morning and 45,000 Naira was debited twice! Please fix this urgently.",
        "Hello! My name is Amaka. Do you offer bulk discounts if my company orders 15 laptops next month?",
        "Good afternoon, this is Tunde. How do I reset my account password? No rush, just checking."
    ]
    run_workflow(sample_messages)
