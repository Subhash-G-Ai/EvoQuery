import os
import faulthandler

faulthandler.enable()

import streamlit as st
import pandas as pd

# Streamlit Secrets are not automatically exported as environment variables.
# Bridge the optional deployment settings for the existing backend loader.
try:
    for secret_name in ("EVOQUERY_DATASET_REPO", "HF_TOKEN"):
        secret_value = st.secrets.get(secret_name)
        if secret_value:
            os.environ[secret_name] = str(secret_value)
except Exception:
    # Local runs without a secrets.toml can still use ordinary environment vars.
    pass

from evoquery import (
    DATA_DIR, load_metric_catalog, load_database, load_models,
    build_metric_index, understand_query, execute_question,
    is_comparison_question, extract_comparison_request, run_comparison,
    resolve_metric_choice,
)

st.set_page_config(page_title="EvoQuery", page_icon="📊", layout="wide")
st.title("EvoQuery")
st.caption("Ask questions about the Olist e-commerce database in natural language.")


@st.cache_resource(show_spinner=False)
def initialize_app():
    print("[EvoQuery startup] 1/4 loading metric catalog", flush=True)
    catalog = load_metric_catalog()
    print("[EvoQuery startup] 2/4 loading Olist database", flush=True)
    conn, schema_catalog, relationship_catalog = load_database(DATA_DIR)
    print("[EvoQuery startup] 3/4 loading embedding and Qwen models", flush=True)
    embedding_model, tokenizer, llm_model = load_models()
    print("[EvoQuery startup] 4/4 building FAISS metric index", flush=True)
    index, metric_mapping = build_metric_index(catalog, embedding_model)
    print("[EvoQuery startup] initialization complete", flush=True)
    return (catalog, conn, schema_catalog, relationship_catalog,
            embedding_model, tokenizer, llm_model, index, metric_mapping)


def show_answer(payload):
    kind = payload.get("kind")
    if kind == "comparison":
        data = payload["data"]
        st.markdown(f"**Metric:** `{data['metric']}`")
        c1, c2, c3 = st.columns(3)
        c1.metric("Period 1", f"R$ {data['values'][0]:,.2f}")
        c2.metric("Period 2", f"R$ {data['values'][1]:,.2f}")
        c3.metric("Absolute change", f"R$ {data['absolute_change']:+,.2f}")
        if data["percentage_change"] is None:
            st.info("Percentage change is unavailable because the first period has zero sales.")
        else:
            st.metric("Percentage change", f"{data['percentage_change']:+.2f}%")
        chart = pd.DataFrame({"Period": data["labels"], "Value": data["values"]}).set_index("Period")
        st.bar_chart(chart)
        return

    if kind == "query":
        data = payload["data"]
        if data.get("status") != "success":
            st.error("The query could not be completed.")
            if data.get("errors"):
                for error in data["errors"]:
                    st.write(f"- {error}")
            if data.get("sql"):
                with st.expander("Generated SQL"):
                    st.code(data["sql"], language="sql")
            return

        st.success(f"Query completed using metric: {data['metric']}")
        frame = data["result"]
        st.dataframe(frame, use_container_width=True)
        numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
        if numeric and len(frame) > 1:
            first_col = frame.columns[0]
            if first_col not in numeric:
                chart_frame = frame.set_index(first_col)[numeric]
                q = payload.get("question", "").lower()
                if any(word in q for word in ["monthly", "yearly", "quarterly", "trend", "over time"]):
                    st.line_chart(chart_frame)
                else:
                    st.bar_chart(chart_frame)
        with st.expander("Generated SQL"):
            st.code(data["sql"], language="sql")
        if data.get("warnings"):
            for warning in data["warnings"]:
                st.caption(warning)

    elif kind == "clarification":
        st.info(payload["text"])
        for i, option in enumerate(payload.get("options", []), 1):
            st.markdown(f"**{i}. {option['label']}**  `({option['metric_name']})`")
        st.caption("Reply with the option number or the metric you mean.")
    elif kind == "message":
        st.write(payload["text"])


def add_assistant(payload):
    st.session_state.messages.append({"role": "assistant", "payload": payload})


try:
    with st.spinner("Starting EvoQuery and loading its models and database. The first startup can take a few minutes..."):
        (metric_catalog, conn, schema_catalog, relationship_catalog,
         embedding_model, tokenizer, llm_model, index, metric_mapping) = initialize_app()
except FileNotFoundError as exc:
    st.error("The Olist dataset is not installed in this application yet.")
    st.write(str(exc))
    st.markdown("Configure `EVOQUERY_DATASET_REPO` in Streamlit Secrets with the public dataset repository ID that contains `olist_dataset.zip`.")
    st.markdown("Dataset source: [Olist Brazilian E-Commerce Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)")
    st.stop()
except Exception as exc:
    st.error("EvoQuery could not initialize.")
    st.exception(exc)
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "payload": {"kind": "message", "text": "Hi! Ask me a question about sales, orders, customers, products, sellers, payments, reviews, or date comparisons."}
    }]
if "pending" not in st.session_state:
    st.session_state.pending = None

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.write(message["content"])
        else:
            show_answer(message["payload"])

question = st.chat_input("Ask EvoQuery a question...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    pending = st.session_state.pending
    with st.chat_message("assistant"):
        try:
            with st.spinner("Understanding your question..."):
                if pending:
                    chosen = resolve_metric_choice(question, pending["options"], tokenizer, llm_model)
                    if not chosen:
                        payload = {
                            "kind": "clarification",
                            "text": "I couldn't match that reply to one of the options. Please reply with an option number or its metric name.",
                            "options": pending["options"],
                        }
                    else:
                        st.session_state.pending = None
                        if pending["kind"] == "comparison":
                            details = dict(pending["details"])
                            details["metric"] = chosen
                            result = run_comparison(details, conn)
                            payload = {"kind": "comparison", "data": result}
                        else:
                            result = execute_question(
                                pending["question"], chosen, conn, metric_catalog,
                                schema_catalog, relationship_catalog, tokenizer, llm_model,
                            )
                            payload = {"kind": "query", "question": pending["question"], "data": result}
                elif is_comparison_question(question):
                    comparison = extract_comparison_request(question, tokenizer, llm_model)
                    if comparison["status"] == "ready":
                        result = run_comparison(comparison["details"], conn)
                        payload = {"kind": "comparison", "data": result}
                    elif comparison["status"] == "clarification_required":
                        st.session_state.pending = {
                            "kind": "comparison", "details": comparison["details"],
                            "options": comparison["options"],
                        }
                        payload = {
                            "kind": "clarification", "text": "Which sales definition should I compare?",
                            "options": comparison["options"],
                        }
                    else:
                        payload = {"kind": "message", "text": comparison.get("message", "Please clarify the two date ranges.")}
                else:
                    decision = understand_query(
                        question, metric_catalog, index, metric_mapping,
                        embedding_model, tokenizer, llm_model,
                    )
                    if decision["status"] == "clear":
                        result = execute_question(
                            question, decision["selected_metric"], conn, metric_catalog,
                            schema_catalog, relationship_catalog, tokenizer, llm_model,
                        )
                        payload = {"kind": "query", "question": question, "data": result}
                    elif decision["status"] == "clarification_required":
                        st.session_state.pending = {
                            "kind": "query", "question": question,
                            "options": decision["options"],
                        }
                        payload = {
                            "kind": "clarification",
                            "text": decision.get("clarification_question", "Could you clarify what you mean?"),
                            "options": decision["options"],
                        }
                    else:
                        payload = {"kind": "message", "text": decision.get("reason", "Please rephrase your question with more detail.")}
        except Exception as exc:
            payload = {"kind": "message", "text": f"EvoQuery encountered an error while processing that question: {exc}"}

        show_answer(payload)
        add_assistant(payload)
