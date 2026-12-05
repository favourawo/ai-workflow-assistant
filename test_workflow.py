"""End-to-end behaviour of main.run_workflow with a fake model."""
import main


def test_run_workflow_logs_one_ticket_per_message(gemini, ticket_json, read_tickets):
    gemini(
        ticket_json(customer_name="Amaka", urgency="Low"),
        ticket_json(customer_name="Tunde", urgency="Medium"),
    )
    main.run_workflow(["first message", "second message"])
    assert [row["customer_name"] for row in read_tickets()] == ["Amaka", "Tunde"]


def test_run_workflow_escalates_only_high_urgency_tickets(gemini, ticket_json, escalations, read_tickets):
    gemini(
        ticket_json(customer_name="Amaka", urgency="Low"),
        ticket_json(customer_name="Tunde", urgency="High", summary="Account locked before a presentation"),
        ticket_json(customer_name="Ngozi", urgency="Medium"),
    )
    main.run_workflow(["a", "b", "c"])
    assert len(read_tickets()) == 3
    assert escalations == [("Tunde", "Account locked before a presentation")]


def test_run_workflow_keeps_going_after_a_failed_message(gemini, ticket_json, escalations, read_tickets, capsys):
    gemini(
        ticket_json(customer_name="Amaka", urgency="Low"),
        RuntimeError("Gemini API unavailable"),
        ticket_json(customer_name="Tunde", urgency="High"),
    )
    main.run_workflow(["a", "b", "c"])
    assert [row["customer_name"] for row in read_tickets()] == ["Amaka", "Tunde"]
    assert "Failed to process message #2" in capsys.readouterr().out
    assert [name for name, _ in escalations] == ["Tunde"]


def test_run_workflow_stores_nothing_when_the_model_replies_with_invalid_json(gemini, read_tickets, capsys):
    gemini("not json at all")
    main.run_workflow(["a"])
    assert read_tickets() == []
    assert "Failed to process message #1" in capsys.readouterr().out


def test_run_workflow_with_no_messages_leaves_an_empty_database(workdir, read_tickets):
    main.run_workflow([])
    assert (workdir / "tickets.db").exists()
    assert read_tickets() == []


def test_run_workflow_sends_the_messages_to_the_model_in_order(gemini, ticket_json):
    client = gemini(ticket_json())
    main.run_workflow(["first message", "second message"])
    contents = [call["contents"] for call in client.models.calls]
    assert "first message" in contents[0]
    assert "second message" in contents[1]


def test_run_workflow_stores_defaults_when_the_model_omits_fields(gemini, escalations, read_tickets):
    gemini("{}")
    main.run_workflow(["a"])
    (row,) = read_tickets()
    assert (row["customer_name"], row["category"], row["urgency"]) == ("Unknown", "General", "Low")
    assert escalations == []
