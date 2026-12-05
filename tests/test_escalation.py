"""The escalation handler."""
import main


def test_escalate_urgent_ticket_announces_the_customer_and_the_summary(capsys):
    main.escalate_urgent_ticket("Chinedu", "Duplicate debit of 45,000 Naira")
    output = capsys.readouterr().out
    assert "AUTOMATION TRIGGERED" in output
    assert "Chinedu" in output
    assert "Duplicate debit of 45,000 Naira" in output
