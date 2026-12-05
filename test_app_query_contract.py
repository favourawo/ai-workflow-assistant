"""app.py is a Streamlit script, so it cannot be imported in a test.

These checks read the SQL it runs and make sure it still matches the schema
main.py creates.
"""
import ast
import re
import sqlite3
from pathlib import Path

import main

APP = Path(__file__).resolve().parents[1] / "app.py"


def dashboard_query() -> str:
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            statement = " ".join(node.value.split())
            if statement.upper().startswith("SELECT"):
                return statement
    raise AssertionError("no SELECT statement found in app.py")


def test_dashboard_query_only_reads_columns_that_exist(workdir):
    main.init_db()
    selected = re.search(r"SELECT (.+?) FROM", dashboard_query(), re.I).group(1)
    columns = [name.strip() for name in selected.split(",")]
    connection = sqlite3.connect(workdir / "tickets.db")
    try:
        schema = [row[1] for row in connection.execute("PRAGMA table_info(support_tickets)")]
    finally:
        connection.close()
    assert columns and set(columns) <= set(schema)


def test_dashboard_query_returns_the_saved_ticket(workdir, ticket):
    main.init_db()
    main.save_ticket(ticket)
    connection = sqlite3.connect(workdir / "tickets.db")
    try:
        rows = connection.execute(dashboard_query()).fetchall()
    finally:
        connection.close()
    assert len(rows) == 1
    assert rows[0][1] == ticket["customer_name"]
    assert rows[0][5][:19]  # app.py slices the timestamp like this
