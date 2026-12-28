"""Authenticated HTTP and MCP interfaces for the EvoQuery NL-to-SQL backend.

Run with: uvicorn api:app --host 0.0.0.0 --port 8000
The API is a separate service from Streamlit; both reuse evoquery.py.
"""
from __future__ import annotations

import hmac
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

from evoquery import (
    DATA_DIR,
    build_metric_index,
    execute_question,
    extract_comparison_request,
    is_comparison_question,
    load_database,
    load_metric_catalog,
    load_models,
    resolve_metric_choice,
    run_comparison,
    understand_query,
)

# The in-memory DuckDB connection and local model are shared, so serialize
# inference/query execution to avoid concurrent access races.
_backend_lock = threading.RLock()
_sessions: dict[str, dict[str, Any]] = {}
_SESSION_TTL_SECONDS = 30 * 60
_MAX_SESSIONS = 500
mcp = MCPServer("EvoQuery")


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(default=None, min_length=1, max_length=128)


def _clean_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    clean = frame.astype(object).where(pd.notna(frame), None)
    records: list[dict[str, Any]] = []
    for row in clean.to_dict(orient="records"):
        safe_row: dict[str, Any] = {}
        for key, value in row.items():
            if hasattr(value, "item"):
                value = value.item()
            if hasattr(value, "isoformat") and not isinstance(value, str):
                value = value.isoformat()
            safe_row[str(key)] = value
        records.append(safe_row)
    return records


def _public_options(options: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "metric_name": str(option.get("metric_name", "")),
            "label": str(option.get("label", "")),
        }
        for option in options
    ]


def _message(text: str, session_id: str) -> dict[str, Any]:
    return {"status": "message", "text": text, "session_id": session_id}


def _query_payload(question: str, metric: str, state: dict[str, Any]) -> dict[str, Any]:
    result = execute_question(
        question,
        metric,
        state["conn"],
        state["catalog"],
        state["schema"],
        state["relationships"],
        state["tokenizer"],
        state["llm"],
    )
    if result.get("status") != "success":
        return {
            "status": "error",
            "metric": metric,
            "sql": result.get("sql"),
            "errors": result.get("errors", ["Query execution failed."]),
        }
    frame = result["result"]
    return {
        "status": "success",
        "kind": "query",
        "metric": result["metric"],
        "sql": result["sql"],
        "columns": [str(column) for column in frame.columns],
        "rows": _clean_records(frame),
        "row_count": int(len(frame)),
        "warnings": [str(item) for item in result.get("warnings", [])],
    }


def _comparison_payload(details: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    result = run_comparison(details, state["conn"])
    return {"status": "success", "kind": "comparison", "data": result}


def _get_session(session_id: str | None) -> tuple[str, dict[str, Any]]:
    now = time.time()
    expired = [key for key, value in _sessions.items()
               if now - value.get("updated_at", now) > _SESSION_TTL_SECONDS]
    for key in expired:
        _sessions.pop(key, None)
    if session_id and session_id in _sessions:
        current = _sessions[session_id]
        current["updated_at"] = now
        return session_id, current
    if len(_sessions) >= _MAX_SESSIONS:
        oldest = min(_sessions, key=lambda key: _sessions[key].get("updated_at", 0))
        _sessions.pop(oldest, None)
    new_id = session_id or str(uuid.uuid4())
    current = {"pending": None, "updated_at": now}
    _sessions[new_id] = current
    return new_id, current


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the exact same backend used by Streamlit. Startup fails closed
    # if the dataset or model cannot be loaded.
    app.state.ready = False
    catalog = load_metric_catalog()
    conn, schema, relationships = load_database(DATA_DIR)
    embedding, tokenizer, llm = load_models()
    index, mapping = build_metric_index(catalog, embedding)
    app.state.backend = {
        "catalog": catalog,
        "conn": conn,
        "schema": schema,
        "relationships": relationships,
        "embedding": embedding,
        "tokenizer": tokenizer,
        "llm": llm,
        "index": index,
        "mapping": mapping,
    }
    app.state.ready = True
    try:
        async with mcp.session_manager.run():
            yield
    finally:
        try:
            conn.close()
        except Exception:
            pass


app = FastAPI(
    title="EvoQuery API and MCP",
    version="1.0.0",
    description="Authenticated natural-language analytics for the Olist dataset.",
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


def require_api_key(x_evoquery_api_key: str | None = Header(default=None)) -> None:
    expected = os.getenv("EVOQUERY_API_KEY", "")
    if len(expected) < 24:
        raise HTTPException(status_code=503, detail="API authentication is not configured.")
    if not x_evoquery_api_key or not hmac.compare_digest(x_evoquery_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid API key.")


@app.middleware("http")
async def protect_mcp_endpoint(request: Request, call_next):
    # MCP calls use the same secret as REST, sent as a custom header configured
    # in the private ChatGPT plugin connection. Never accept it in query params.
    if request.url.path.startswith("/mcp"):
        expected = os.getenv("EVOQUERY_API_KEY", "")
        supplied = request.headers.get("X-EvoQuery-API-Key", "")
        if len(expected) < 24 or not hmac.compare_digest(supplied, expected):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/health")
def health() -> dict[str, str]:
    ready = bool(getattr(app.state, "ready", False))
    return {"status": "ready" if ready else "starting"}


@app.post("/v1/query", dependencies=[Depends(require_api_key)])
def query(request: QueryRequest) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be blank.")

    with _backend_lock:
        state = app.state.backend
        session_id, session = _get_session(request.session_id)
        pending = session.get("pending")

        try:
            if pending:
                chosen = resolve_metric_choice(
                    question,
                    pending["options"],
                    state["tokenizer"],
                    state["llm"],
                )
                if not chosen:
                    return {
                        "status": "clarification_required",
                        "kind": "clarification",
                        "text": "I couldn't match that reply. Please choose an option number or metric name.",
                        "options": _public_options(pending["options"]),
                        "session_id": session_id,
                    }
                session["pending"] = None
                if pending["kind"] == "comparison":
                    details = dict(pending["details"])
                    details["metric"] = chosen
                    response = _comparison_payload(details, state)
                else:
                    response = _query_payload(pending["question"], chosen, state)
                response["session_id"] = session_id
                return response

            if is_comparison_question(question):
                comparison = extract_comparison_request(
                    question, state["tokenizer"], state["llm"]
                )
                if comparison["status"] == "ready":
                    response = _comparison_payload(comparison["details"], state)
                    response["session_id"] = session_id
                    return response
                if comparison["status"] == "clarification_required":
                    session["pending"] = {
                        "kind": "comparison",
                        "details": comparison["details"],
                        "options": comparison["options"],
                    }
                    return {
                        "status": "clarification_required",
                        "kind": "clarification",
                        "text": "Which sales definition should I compare?",
                        "options": _public_options(comparison["options"]),
                        "session_id": session_id,
                    }
                return _message(
                    comparison.get("message", "Please provide two clear date ranges."),
                    session_id,
                )

            decision = understand_query(
                question,
                state["catalog"],
                state["index"],
                state["mapping"],
                state["embedding"],
                state["tokenizer"],
                state["llm"],
            )
            if decision["status"] == "clear":
                response = _query_payload(question, decision["selected_metric"], state)
                response["session_id"] = session_id
                return response
            if decision["status"] == "clarification_required":
                session["pending"] = {
                    "kind": "query",
                    "question": question,
                    "options": decision["options"],
                }
                return {
                    "status": "clarification_required",
                    "kind": "clarification",
                    "text": decision.get(
                        "clarification_question",
                        "Could you clarify what you mean?",
                    ),
                    "options": _public_options(decision["options"]),
                    "session_id": session_id,
                }
            return _message(
                decision.get(
                    "reason",
                    "I could not confidently interpret that question. Please rephrase it.",
                ),
                session_id,
            )
        except HTTPException:
            raise
        except Exception:
            # Avoid returning internal paths, model prompts, or stack traces.
            return _message(
                "EvoQuery could not process that request. Please try again.",
                session_id,
            )


@mcp.tool()
def ask_evoquery(question: str, session_id: str | None = None) -> dict[str, Any]:
    """Ask EvoQuery about Olist sales, orders, customers, products, or sellers.

    Reuse the returned session_id when answering a clarification question.
    The tool returns query rows and read-only SQL, or comparison values and
    clarification options when the business metric is ambiguous.
    """
    request = QueryRequest(question=question, session_id=session_id)
    return query(request)


# The deployment must set EVOQUERY_ALLOWED_HOSTS to its exact public hostname,
# e.g. "your-service.example.com,your-service.example.com:*".
_allowed_hosts = [
    host.strip()
    for host in os.getenv(
        "EVOQUERY_ALLOWED_HOSTS",
        "localhost,localhost:*,127.0.0.1,127.0.0.1:*",
    ).split(",")
    if host.strip()
]
_mcp_transport_security = TransportSecuritySettings(allowed_hosts=_allowed_hosts)
_mcp_asgi = mcp.streamable_http_app(
    streamable_http_path="/",
    json_response=True,
    stateless_http=True,
    transport_security=_mcp_transport_security,
)
app.mount("/mcp", _mcp_asgi)
