import os
import re
import faulthandler
import traceback

faulthandler.enable()

import streamlit as st
import pandas as pd

# Streamlit Secrets are not automatically exported as environment variables.
try:
    for secret_name in ("EVOQUERY_DATASET_REPO", "HF_TOKEN"):
        secret_value = st.secrets.get(secret_name)
        if secret_value:
            os.environ[secret_name] = str(secret_value)
except Exception:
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
        if data.get("category_filter"):
            st.caption(f"Category filter: {data['category_filter']}")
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
            for error in data.get("errors", []):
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
            q = payload.get("question", "").lower()
            time_columns = [
                c for c in frame.columns
                if c not in numeric and (
                    pd.api.types.is_datetime64_any_dtype(frame[c])
                    or any(token in str(c).lower() for token in ["date", "month", "year", "period", "time"])
                )
            ]
            if time_columns:
                time_col = time_columns[0]
                other_dimensions = [
                    c for c in frame.columns
                    if c not in numeric and c != time_col
                ]
                if other_dimensions and len(numeric) == 1:
                    chart_data = frame.pivot_table(
                        index=time_col, columns=other_dimensions[0],
                        values=numeric[0], aggfunc="sum"
                    )
                    st.line_chart(chart_data)
                else:
                    st.line_chart(frame.set_index(time_col)[numeric])
            else:
                first_col = next((c for c in frame.columns if c not in numeric), None)
                if first_col:
                    chart_frame = frame.set_index(first_col)[numeric]
                    if any(word in q for word in ["monthly", "yearly", "quarterly", "weekly", "daily", "trend", "over time", "growth"]):
                        st.line_chart(chart_frame)
                    else:
                        st.bar_chart(chart_frame)
        with st.expander("Generated SQL"):
            st.code(data["sql"], language="sql")
        for warning in data.get("warnings", []):
            st.caption(warning)

    elif kind == "clarification":
        st.info(payload["text"])
        for i, option in enumerate(payload.get("options", []), 1):
            st.markdown(f"**{i}. {option['label']}**  `({option['metric_name']})`")
        st.caption("Choose one of the buttons below, or type the option number.")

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
if "selected_metric_choice" not in st.session_state:
    st.session_state.selected_metric_choice = None

# Render conversation history.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.write(message["content"])
        else:
            show_answer(message["payload"])

# Clarification choices are real buttons, not just numbered text.
if st.session_state.pending:
    st.markdown("#### Choose the sales definition")
    options = st.session_state.pending["options"]
    cols = st.columns(min(2, len(options)))
    for i, option in enumerate(options):
        with cols[i % len(cols)]:
            if st.button(
                f"Option {i + 1}: {option['label']}",
                key=f"metric_choice_{i}_{option['metric_name']}",
                use_container_width=True,
            ):
                st.session_state.selected_metric_choice = {
                    "metric_name": option["metric_name"],
                    "label": option["label"],
                    "number": i + 1,
                }
                st.rerun()

question = st.chat_input("Ask EvoQuery a question...")

# A button selection and a typed reply use the same processing path.
button_choice = st.session_state.selected_metric_choice
if button_choice:
    st.session_state.selected_metric_choice = None
    user_input = str(button_choice["number"])
    chosen_metric_from_button = button_choice["metric_name"]
    display_input = f"Selected option {button_choice['number']}: {button_choice['label']}"
elif question:
    user_input = question
    chosen_metric_from_button = None
    display_input = question
else:
    user_input = None
    chosen_metric_from_button = None
    display_input = None

if user_input is not None:
    st.session_state.messages.append({"role": "user", "content": display_input})
    with st.chat_message("user"):
        st.write(display_input)

    pending = st.session_state.pending
    with st.chat_message("assistant"):
        try:
            with st.status("Working on your question...", expanded=True) as progress:
                if pending:
                    progress.update(label="Resolving your clarification...", state="running")
                    if chosen_metric_from_button:
                        chosen = chosen_metric_from_button
                    else:
                        # Exact option matching only. Avoid an extra LLM call for "2".
                        chosen = resolve_metric_choice(user_input, pending["options"], None, None)

                    if not chosen:
                        payload = {
                            "kind": "clarification",
                            "text": "I couldn't match that reply. Please click an option button or enter its number.",
                            "options": pending["options"],
                        }
                    else:
                        st.session_state.pending = None
                        if pending["kind"] == "comparison":
                            progress.update(label="Calculating the comparison...", state="running")
                            details = dict(pending["details"])
                            details["metric"] = chosen
                            result = run_comparison(details, conn)
                            payload = {"kind": "comparison", "data": result}
                        else:
                            progress.update(label="Generating and validating SQL...", state="running")
                            result = execute_question(
                                pending["question"], chosen, conn, metric_catalog,
                                schema_catalog, relationship_catalog, tokenizer, llm_model,
                            )
                            payload = {"kind": "query", "question": pending["question"], "data": result}

                elif is_comparison_question(user_input):
                    progress.update(label="Interpreting the date ranges...", state="running")
                    comparison = extract_comparison_request(user_input, tokenizer, llm_model, conn)
                    if comparison["status"] == "ready":
                        progress.update(label="Calculating the comparison...", state="running")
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
                    progress.update(label="Matching your question to a metric...", state="running")
                    # Defense-in-depth: resolve seller order-ranking questions
                    # before semantic retrieval. This keeps the app-level route
                    # deterministic even if metric retrieval/reranking changes.
                    q_lower = user_input.lower()
                    seller_order_intent = (
                        re.search(r"\b(sellers?|vendors?)\b", q_lower)
                        and re.search(r"\borders?\b", q_lower)
                        and not re.search(r"\b(sales|revenue|turnover|earnings)\b", q_lower)
                    )
                    seller_metric_available = (
                        "seller_order_count" in set(metric_catalog["metric_name"].astype(str))
                    )
                    # Route unique-customer counts at the app boundary, before
                    # semantic retrieval or the LLM classifier can abstain.
                    unique_customer_intent = bool(re.search(
                        r"\b(unique|distinct)\s+customers?\b|\b(customers?\s+(?:(?:who|that)\s+)?(?:have\s+)?placed\s+orders?)\b|\bhow\s+many\s+customers?\b",
                        q_lower,
                    ))
                    unique_customer_metric_available = (
                        "unique_customer_count" in set(metric_catalog["metric_name"].astype(str))
                    )
                    if unique_customer_intent and unique_customer_metric_available:
                        print("[EvoQuery routing] unique_customer_count selected by deterministic app rule", flush=True)
                        decision = {
                            "status": "clear",
                            "selected_metric": "unique_customer_count",
                            "reason": "Unique-customer count intent; count distinct customer IDs.",
                        }
                    elif seller_order_intent and seller_metric_available:
                        print("[EvoQuery routing] seller_order_count selected by deterministic app rule", flush=True)
                        decision = {
                            "status": "clear",
                            "selected_metric": "seller_order_count",
                            "reason": "Seller order-ranking intent; count distinct orders per seller.",
                        }
                    else:
                        decision = understand_query(
                            user_input, metric_catalog, index, metric_mapping,
                            embedding_model, tokenizer, llm_model,
                        )
                        print(
                            "[EvoQuery routing] metric decision: "
                            + str(decision.get("status"))
                            + " / "
                            + str(decision.get("selected_metric", decision.get("reason", ""))),
                            flush=True,
                        )
                    if decision["status"] == "clear":
                        progress.update(label="Generating, validating, and running SQL...", state="running")
                        result = execute_question(
                            user_input, decision["selected_metric"], conn, metric_catalog,
                            schema_catalog, relationship_catalog, tokenizer, llm_model,
                        )
                        payload = {"kind": "query", "question": user_input, "data": result}
                    elif decision["status"] == "clarification_required":
                        st.session_state.pending = {
                            "kind": "query", "question": user_input,
                            "options": decision["options"],
                        }
                        payload = {
                            "kind": "clarification", "text": decision.get("clarification_question", "Could you clarify what you mean?"),
                            "options": decision["options"],
                        }
                    else:
                        payload = {"kind": "message", "text": decision.get("reason", "Please rephrase your question with more detail.")}

                progress.update(label="Finished.", state="complete", expanded=False)

        except Exception as exc:
            print("[EvoQuery request error] " + traceback.format_exc(), flush=True)
            payload = {
                "kind": "message",
                "text": f"EvoQuery encountered an error: {type(exc).__name__}: {exc}. Please try again; the error has been logged.",
            }

        show_answer(payload)
        add_assistant(payload)
