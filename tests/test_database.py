"""Storage: the SQLite schema main.py creates and the rows save_ticket writes."""
import sqlite3
from datetime import datetime

import main

COLUMNS = ["id", "customer_name", "category", "urgency", "summary", "suggested_reply", "created_at"]


def columns_of(database):
    connection = sqlite3.connect(database)
    try:
        return [row[1] for row in connection.execute("PRAGMA table_info(support_tickets)")]
    finally:
        connection.close()


def test_init_db_creates_the_support_tickets_table(workdir):
    main.init_db()
    assert columns_of(workdir / "tickets.db") == COLUMNS


def test_init_db_can_run_twice_without_losing_tickets(workdir, read_tickets, ticket):
    main.init_db()
    main.save_ticket(ticket)
    main.init_db()
    assert len(read_tickets()) == 1


def test_save_ticket_stores_every_field(workdir, read_tickets, ticket):
    main.init_db()
    main.save_ticket(ticket)
    (row,) = read_tickets()
    assert row["id"] == 1
    for key, value in ticket.items():
        assert row[key] == value


def test_created_at_is_an_iso_timestamp_the_dashboard_can_slice(workdir, read_tickets, ticket):
    main.init_db()
    main.save_ticket(ticket)
    created_at = read_tickets()[0]["created_at"]
    assert len(created_at) >= 19  # app.py displays created_at[:19]
    datetime.fromisoformat(created_at)


def test_save_ticket_fills_in_defaults_for_missing_keys(workdir, read_tickets):
    main.init_db()
    main.save_ticket({})
    (row,) = read_tickets()
    assert row["customer_name"] == "Unknown"
    assert row["category"] == "General"
    assert row["urgency"] == "Low"
    assert row["summary"] == ""
    assert row["suggested_reply"] == ""


def test_save_ticket_keeps_values_that_are_present_but_empty(workdir, read_tickets):
    main.init_db()
    main.save_ticket({"customer_name": "", "category": None})
    (row,) = read_tickets()
    assert row["customer_name"] == ""
    assert row["category"] is None


def test_save_ticket_numbers_tickets_in_insertion_order(workdir, read_tickets, ticket):
    main.init_db()
    for name in ("Amaka", "Tunde", "Ngozi"):
        main.save_ticket({**ticket, "customer_name": name})
    rows = read_tickets()
    assert [row["id"] for row in rows] == [1, 2, 3]
    assert [row["customer_name"] for row in rows] == ["Amaka", "Tunde", "Ngozi"]


def test_save_ticket_treats_quotes_and_sql_keywords_as_plain_text(workdir, read_tickets, ticket):
    main.init_db()
    tricky = "Robert'); DROP TABLE support_tickets;--"
    main.save_ticket({**ticket, "customer_name": tricky})
    assert read_tickets()[0]["customer_name"] == tricky


def test_save_ticket_stores_values_outside_the_contract_unchanged(workdir, read_tickets):
    """Characterisation: nothing validates the model output before it is stored.

    A category or urgency the prompt never allowed is saved exactly as it arrives.
    If validation is added later, replace this test with one that expects the
    invalid value to be rejected or corrected.
    """
    main.init_db()
    main.save_ticket({"category": "Payments", "urgency": "Critical"})
    (row,) = read_tickets()
    assert row["category"] == "Payments"
    assert row["urgency"] == "Critical"
