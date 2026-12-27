# EvoQuery API and ChatGPT MCP deployment

This adds a separate authenticated service alongside the existing Streamlit UI.
It reuses `evoquery.py`; it does not replace `app.py` or change the Streamlit
entry point. Streamlit Community Cloud serves the UI, not an additional FastAPI
or MCP listener, so deploy this folder as a second Docker web service.

## What is included

- `GET /health`: public readiness check.
- `POST /v1/query`: authenticated JSON API.
- `/mcp`: Streamable HTTP MCP endpoint exposing `ask_evoquery`.
- Follow-up clarification is supported by reusing the returned `session_id`.
- Results include rows and generated read-only SQL; comparison results include
  both period values and percentage/absolute change.
- No endpoint accepts arbitrary SQL. All SQL continues through EvoQuery's
  existing SQLGlot validation and DuckDB execution path.

## Deploy the API/MCP service

Create a separate Docker web service from this repository and select
`Dockerfile.api` as its Dockerfile. Keep the Streamlit deployment unchanged.

Set these environment variables in the API service's secret/configuration panel:

| Variable | Value |
|---|---|
| `EVOQUERY_DATASET_REPO` | `Subhash220/evoquery-olist` |
| `EVOQUERY_API_KEY` | A randomly generated secret of at least 24 characters |
| `EVOQUERY_ALLOWED_HOSTS` | The exact API hostname, both bare and wildcard-port forms, comma-separated |
| `EVOQUERY_DATA_DIR` | Optional; defaults to `/app/data` |

Generate a key locally with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Do not commit the generated key or send it in chat. Set the hostname allowlist
after the host assigns the service URL. For example, if the assigned host is
`evoquery-api.example.com`, set
`EVOQUERY_ALLOWED_HOSTS=evoquery-api.example.com,evoquery-api.example.com:*`.
The MCP server rejects unlisted Host headers.

The service downloads the same Olist dataset, Sentence-BERT model, and quantized
Qwen model on first startup. It therefore needs sufficient RAM, disk, outbound
network access, and startup time. A free tier may sleep, time out, or lack enough
memory; check the selected host's current limits before relying on it.

## Smoke tests

Replace the URL and use the API key only in your local terminal:

```bash
curl -i https://YOUR_API_HOST/health

curl -sS https://YOUR_API_HOST/v1/query \
  -H "Content-Type: application/json" \
  -H "X-EvoQuery-API-Key: YOUR_API_KEY" \
  -d '{"question":"How many orders were placed?"}'
```

Expected API behavior:
- A successful query returns `status=success`, rows, columns, metric and SQL.
- An ambiguous question such as `Show me total sales` returns
  `status=clarification_required` and metric options.
- Send the chosen option in a second request with the same `session_id`.
- A comparison request returns the two values and change calculation, or asks
  for a sales definition when the wording is ambiguous.

The MCP endpoint is `https://YOUR_API_HOST/mcp`. It uses the same key in the
custom HTTP header `X-EvoQuery-API-Key`. The private ChatGPT plugin manifest
must declare Streamable HTTP and custom-header API-key authentication for that
header. Do not create or connect that plugin until the deployed endpoint has
passed the smoke tests.

## Operational notes

The backend currently holds DuckDB and the model in process memory. Run one
worker/replica initially; multiple workers would each load another model and
have independent clarification sessions. Sessions expire after 30 minutes and
are held in memory, so a service restart clears pending clarifications.
