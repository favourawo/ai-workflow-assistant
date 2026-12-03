# AI Customer Triage & Workflow Assistant

An automated AI operations prototype that ingests unstructured customer messages, extracts structured metadata using Gemini (`gemini-3.5-flash-lite`), persists tickets in SQLite, and triggers conditional escalation workflows for high-urgency issues.

## Key Features
- **Structured Output Extraction:** Uses low-temperature prompting and JSON schema enforcement to extract customer name, issue category, urgency level, summary, and a suggested reply.
- **Database Persistence:** Automatically logs every processed ticket into a local SQLite database (`tickets.db`).
- **Conditional Workflow Automation:** Routes `High` urgency tickets to an automated escalation handler.

## Tech Stack
- **Language:** Python 3
- **LLM SDK:** `google-genai` (`gemini-3.5-flash-lite`)
- **Database:** SQLite (`sqlite3`)
- **Environment Management:** `python-dotenv`

## Setup & Usage
1. Clone the repository and create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory and add your Gemini API key:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
4. Run the workflow:
   ```bash
   python main.py
   ```