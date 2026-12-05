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
├── app.py                 # Streamlit web interface for live demo & ticket log
├── main.py                # Core AI extraction, SQLite storage, and CLI workflow runner
├── benchmarks/            # Labelled customer messages used for evaluation
│   ├── customer_messages.jsonl
│   └── README.md          # Case format and labelling rules
├── evals/                 # Evaluation harness and the offline stub model
│   ├── evaluate.py
│   └── stub_model.py
├── tests/                 # pytest suite (no API key or network needed)
├── pytest.ini             # pytest configuration
├── requirements.txt       # Project dependencies
├── requirements-dev.txt   # Test-only dependencies
├── .gitignore             # Excludes .env, venv/, local SQLite database, reports/
└── README.md              # Project documentation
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

## 🧪 Tests

```cmd
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest
```

The suite needs no API key and makes no network call: the Gemini client is replaced with a fake one and every test runs in a temporary directory. It covers:

- the SQLite schema and what `save_ticket` writes
- the prompt contract (allowed categories, urgencies, keys and summary length) and the model call settings
- JSON parsing and error propagation in `analyze_message`
- escalation routing and error recovery in `run_workflow`
- the dashboard query in `app.py` against the schema in `main.py`
- the benchmark file and the evaluation harness

For a coverage report:

```cmd
python -m pytest --cov=main --cov=evals --cov-report=term-missing
```

## 📊 Evaluation

`evals/evaluate.py` runs every benchmark message through the real workflow (`analyze_message` → `save_ticket` → escalation routing) and scores the result.

```cmd
python evals/evaluate.py                 :: offline baseline with a keyword stub, no API key
python evals/evaluate.py --live          :: real Gemini calls, needs GEMINI_API_KEY
python evals/evaluate.py --live --limit 10 --delay 1
```

Each run writes `reports/eval_report.md` and `reports/eval_report.json` (the `reports/` folder is git-ignored). The report shows:

- valid JSON and contract compliance (five keys, allowed labels, summary of 15 words or fewer)
- category, urgency and customer-name accuracy, with per-class scores and confusion matrices
- escalation precision, recall and F1 against the `High` urgency routing rule
- how often the suggested reply mentions the expected topic
- a failure list with the reason for every case that did not match

A live run exits with code 1 when a metric falls below its threshold (`--min-category-accuracy`, `--min-urgency-accuracy`, `--min-escalation-f1`, `--min-json-valid-rate`, `--min-contract-valid-rate`). Offline runs report the same numbers but do not enforce the thresholds unless `--strict` is passed.

The offline run is a keyword baseline and a check that the harness works. It is not a model result; use `--live` to evaluate Gemini. The benchmark format and labelling rules are in `benchmarks/README.md`.

## 🔮 Future Improvements
- Connect the escalation trigger to a real Slack webhook or SMTP email notification.
- Add a Retrieval-Augmented Generation (RAG) layer over company policy documents so suggested replies cite exact refund and SLA rules.
