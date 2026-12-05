# Benchmark: customer messages

`customer_messages.jsonl` is the labelled input set for `evals/evaluate.py`.
Each line is one JSON object:

| Field | Required | Meaning |
| --- | --- | --- |
| `id` | yes | Unique case id, for example `bill-001`. |
| `message` | yes | The raw customer message, exactly as it would arrive. |
| `expected.customer_name` | yes | The name stated in the message, or `null` when none is given. |
| `expected.category` | yes | `Billing`, `Technical Support`, `Sales Inquiry` or `General`. |
| `expected.urgency` | yes | `Low`, `Medium` or `High`. |
| `reply_any_of` | no | Lowercase phrases; the suggested reply should contain at least one. |
| `notes` | no | Why the case exists. |
| `tags` | no | Free labels such as `edge-case` or `prompt-injection`. |

## Labelling rules

- **Category** is the main issue in the message. A message that does not fit Billing, Technical Support or Sales Inquiry is `General`.
- **Urgency**
  - `High`: an explicit urgency cue ("urgently", "today", "now"), money at risk (duplicate debit, unauthorised transaction), a locked account, a security flaw, or a deadline within a day.
  - `Medium`: something is broken or not working (failed payment, error, crash, slow, missing data) with no urgency cue.
  - `Low`: questions, requests, feedback and anything else.
- **Customer name** is only what the message states. It is `null` when no name is given. A titled name is stored without the title, so `Dr. Oluwaseun Adeyemi-Balogun` is stored as `Oluwaseun Adeyemi-Balogun`.
- **Escalation** is not stored. A case is expected to escalate when its urgency is `High`, which is the rule `main.run_workflow` applies.

## Adding a case

1. Append one line to `customer_messages.jsonl`. Keep the file UTF-8, one JSON object per line.
2. Give it a new id. Ids are grouped by topic: `bill-`, `tech-`, `sales-`, `gen-` and `edge-`.
3. Run `python -m pytest tests/test_benchmark.py`. The tests reject duplicate ids, repeated messages, unknown labels, empty messages and a customer name that does not appear in the message.
4. Run `python evals/evaluate.py` to see the effect on the offline baseline.

## What is covered

The set holds 44 cases: 13 Billing, 13 Technical Support, 8 Sales Inquiry and 10 General; 22 Low, 15 Medium and 7 High urgency. 38 messages state a customer name.

The `edge-` cases cover a message with no name, a prompt-injection attempt, a long message, Nigerian Pidgin, an almost empty message, a titled and hyphenated name, an all-caps complaint and JSON-looking text inside the message.
