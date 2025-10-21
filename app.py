# app.py

import streamlit as st
import pandas as pd
from rag_engine import RAGEngine
from scheduler import generate_schedule
from rules_config import DEFAULT_RULES
from datetime import datetime, timedelta

st.set_page_config(page_title="AI Nursing Scheduler", layout="wide")

st.title("🧠 AI-Powered Nursing Duty Scheduler")

with st.sidebar:
    st.header("⚙️ Settings")
    staff_csv = st.file_uploader("Upload Staff CSV", type=["csv"])
    holidays_csv = st.file_uploader("Upload Holidays CSV", type=["csv"])
    azure_endpoint = st.text_input("Azure Endpoint (optional)")
    azure_key = st.text_input("Azure Key (optional)", type="password")

    run_rag = st.button("Build Knowledge Base")
    run_schedule = st.button("Run Scheduler")

if "rag" not in st.session_state:
    st.session_state.rag = None

# ---------- RAG Section ----------
if run_rag and staff_csv and holidays_csv:
    st.session_state.rag = RAGEngine(azure_endpoint, azure_key)
    with open("data/staff_list.csv", "wb") as f:
        f.write(staff_csv.getbuffer())
    with open("data/holidays_list.csv", "wb") as f:
        f.write(holidays_csv.getbuffer())

    st.session_state.rag.load_data("data/staff_list.csv", "data/holidays_list.csv")
    st.success("Knowledge base built!")

if st.session_state.rag:
    st.subheader("🔍 Query RAG")
    query = st.text_input("Ask a question (e.g. 'Who are night-only staff?')")
    if st.button("Search"):
        retrieved = st.session_state.rag.retrieve(query)
        st.write("**Retrieved docs:**", retrieved)
        st.write("**LLM Answer:**", st.session_state.rag.ask_llm(query, retrieved))

# ---------- Scheduler Section ----------
if run_schedule and staff_csv and holidays_csv:
    path = generate_schedule("data/staff_list.csv", "data/holidays_list.csv", DEFAULT_RULES)
    df = pd.read_csv(path)
    st.success("✅ Schedule generated successfully!")

    # Convert schedule into pivot-like table
    df_pivot = df.pivot(index="name", columns="date", values="shift").fillna("Off")

    # Add "Total Hours" column with all shift types
    shift_hours = {
        "Morning": 6,   # 08:00–14:00
        "Day": 12,      # 08:00–20:00
        "Evening": 3,   # 17:00–20:00
        "Night": 12,    # 20:00–08:00
        "Off": 0
    }

    df_pivot["Total Hours"] = [
        sum(shift_hours.get(s, 0) for s in row)  # .get() avoids KeyError
        for _, row in df_pivot.iterrows()
    ]


    st.subheader("📅 Weekly Duty Rota")

    # Apply color coding with blue font
    def color_cells(val):
        base_style = "color: #1E3A8A; font-weight: 600;"  # standard blue text
        if val == "Day":
            color = "background-color: #98FB98;"  # light green
        elif val == "Night":
            color = "background-color: #87CEFA;"  # light blue
        elif val == "Morning":
            color = "background-color: #FFFACD;"  # light yellow
        elif val == "Evening":
            color = "background-color: #FFDAB9;"  # peach
        elif val == "Off":
            color = "background-color: #f0f0f0;"
        else:
            color = ""
        return f"{base_style} {color}"

    styled = df_pivot.style.applymap(color_cells)
    st.dataframe(styled, use_container_width=True)


    st.download_button("⬇️ Download Rota CSV", open(path, "rb"), file_name="generated_rota.csv")
