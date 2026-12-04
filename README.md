# 🤖 AI Customer Triage & Workflow Assistant - https://aiworkflow-assistant.streamlit.app/

An end-to-end AI operations prototype that ingests unstructured customer messages, extracts structured metadata using Gemini (`gemini-3.5-flash-lite`), persists tickets in SQLite, triggers conditional escalation workflows for high-urgency issues, and provides an interactive **Streamlit** dashboard for live testing.

## ✨ Key Features
- **Structured Output Extraction:** Uses low-temperature prompting (`0.2`) and JSON schema enforcement (`application/json`) to reliably extract customer name, issue category, urgency level, summary, and a suggested reply.
- **Conditional Workflow Automation:** Automatically routes `High` urgency tickets to an escalation handler while processing standard inquiries normally.
- **Database Persistence:** Stores every processed ticket in a local SQLite database (`tickets.db`) for auditing and tracking.
- **Interactive Web Dashboard:** Includes a Streamlit UI (`app.py`) to test incoming messages live, view escalation alerts, inspect raw JSON responses, and browse logged tickets.

## 🛠️ Tech Stack
- **Language:** Python 3
- **LLM SDK:** `google-genai` (`gemini-3.5-flash-lite`)
- **Frontend UI:** Streamlit
- **Database:** SQLite (`sqlite3`)
- **Environment Management:** `python-dotenv`

## 📂 Project Structure
```text
ai-workflow-assistant/
├── app.py              # Streamlit web interface for live demo & ticket log
├── main.py             # Core AI extraction, SQLite storage, and CLI workflow runner
├── requirements.txt    # Project dependencies
├── .gitignore          # Excludes .env, venv/, and local SQLite database
└── README.md           # Project documentation
```

## 🚀 Setup & Installation

1. **Clone the repository and navigate into the folder:**
   ```bash
   git clone https://github.com
   cd ai-workflow-assistant
   ```

2. **Create and activate a virtual environment (Windows):**
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```cmd
   pip install -r requirements.txt
   ```

4. **Configure your API key:**
   Create a `.env` file in the root directory and add your Google Gemini API key:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```

## 💻 Usage

### Option 1: Run the Interactive Web UI (Recommended)
```cmd
streamlit run app.py
```
Open `http://localhost:8501` in your browser to submit customer messages and view the live database log.

### Option 2: Run the Batch CLI Workflow
```cmd
python main.py
```
Processes sample customer messages directly in the terminal and saves them to `tickets.db`.

## 🔮 Future Improvements
- Connect the escalation trigger to a real Slack webhook or SMTP email notification.
- Add a Retrieval-Augmented Generation (RAG) layer over company policy documents so suggested replies cite exact refund and SLA rules.
