import sqlite3
import streamlit as st
from main import init_db, analyze_message, save_ticket

# 1. Page configuration
st.set_page_config(page_title="AI Customer Triage Assistant", page_icon="🤖", layout="wide")
init_db()

st.title("🤖 AI Customer Triage & Workflow Assistant")
st.markdown("Paste an incoming customer message below to classify it, generate a reply, log it to SQLite, and trigger urgent escalations.")

# 2. Input Section
with st.form("triage_form"):
    sample_default = "Hi, my name is Ngozi. My transfer failed twice today and ₦80,000 is still stuck! Please help urgently."
    raw_message = st.text_area("Incoming Customer Message", value=sample_default, height=120)
    submitted = st.form_submit_button("Analyze & Route Ticket")

# 3. Run AI Workflow on Submit
if submitted:
    if not raw_message.strip():
        st.warning("Please enter a customer message first.")
    else:
        with st.spinner("Analyzing message with Gemini..."):
            try:
                result = analyze_message(raw_message)
                save_ticket(result)

                # Trigger visual alert if High urgency
                if result.get("urgency") == "High":
                    st.error(f"🚨 **AUTOMATION TRIGGERED:** High-urgency ticket for **{result.get('customer_name')}** escalated to Operations Team!")

                # Display structured output cleanly
                col1, col2, col3 = st.columns(3)
                col1.metric("Customer", result.get("customer_name", "Unknown"))
                col2.metric("Category", result.get("category", "General"))
                col3.metric("Urgency", result.get("urgency", "Low"))

                st.subheader("Summary")
                st.info(result.get("summary", ""))

                st.subheader("Suggested Reply")
                st.success(result.get("suggested_reply", ""))

                with st.expander("View Raw JSON Output"):
                    st.json(result)

            except Exception as e:
                st.error(f"Workflow failed: {e}")

# 4. Live Database Viewer
st.divider()
st.subheader("📂 Processed Tickets Log (`tickets.db`)")

conn = sqlite3.connect("tickets.db")
cursor = conn.cursor()
cursor.execute("SELECT id, customer_name, category, urgency, summary, created_at FROM support_tickets ORDER BY id DESC")
rows = cursor.fetchall()
conn.close()

if rows:
    table_data = [
        {
            "ID": r[0],
            "Customer": r[1],
            "Category": r[2],
            "Urgency": r[3],
            "Summary": r[4],
            "Timestamp": r[5][:19]
        }
        for r in rows
    ]
    st.dataframe(table_data, width="stretch")
else:
    st.caption("No tickets logged yet. Submit a message above to test!")
