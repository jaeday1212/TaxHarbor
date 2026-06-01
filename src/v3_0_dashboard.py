from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from dash import Dash, dcc, html, dash_table, ctx, Input, Output
import plotly.express as px
import plotly.io as pio

from src.v3_0_settings import Settings


settings = Settings()


# ---------- TaxHarbor theme (matches Streamlit chat) ----------
PRIMARY = "#ea580c"
PRIMARY_HI = "#c2410c"
BG = "#ffffff"
SURFACE = "#ffffff"
SURFACE_2 = "#f7f7f8"
BORDER = "#e5e5e5"
TEXT = "#171717"
TEXT_SOFT = "#525252"
TEXT_MUTE = "#737373"

PLOT_TEMPLATE = {
    "layout": {
        "font": {"family": "Inter, system-ui, sans-serif", "color": TEXT, "size": 13},
        "title": {"font": {"family": "Space Grotesk, Inter, sans-serif", "size": 16, "color": TEXT}, "x": 0.02},
        "paper_bgcolor": SURFACE,
        "plot_bgcolor": SURFACE,
        "colorway": [PRIMARY, "#0ea5e9", "#10b981", "#f59e0b", "#8b5cf6", "#ef4444"],
        "xaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER, "linecolor": BORDER},
        "yaxis": {"gridcolor": BORDER, "zerolinecolor": BORDER, "linecolor": BORDER},
        "margin": {"l": 50, "r": 20, "t": 50, "b": 50},
    }
}
pio.templates["f1taxprep"] = PLOT_TEMPLATE
pio.templates.default = "f1taxprep"


EMPTY_COLUMNS = [
    "timestamp",
    "mode",
    "status",
    "total_latency_s",
    "ttft_s",
    "chunk_count",
    "retry_count",
    "validation_error_count",
    "first_validation_error",
    "final_error",
    "retrieved_chunk_ids",
    "trace_event_count",
]


def _safe_json_loads(line: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return None

    if not isinstance(obj, dict):
        return None

    return obj


def _extract_total_latency(trace: list[dict[str, Any]]) -> float | None:
    """Get the best available latency from a trace.

    Successful runs store latency in the finished event.
    Failed runs may store it in timeout/error/max-retry events.
    """

    for ev in reversed(trace):
        if ev.get("total_latency_s") is not None:
            try:
                return float(ev["total_latency_s"])
            except (TypeError, ValueError):
                return None

    return None


def _extract_chunk_count(trace: list[dict[str, Any]]) -> int | None:
    for ev in trace:
        if ev.get("event") == "context_assembled":
            try:
                return int(ev.get("chunk_count"))
            except (TypeError, ValueError):
                return None

    return None


def _extract_retrieved_chunk_ids(trace: list[dict[str, Any]]) -> str:
    for ev in trace:
        if ev.get("event") == "context_assembled":
            ids = ev.get("retrieved_chunk_ids", [])
            if isinstance(ids, list):
                return ", ".join(str(x) for x in ids)
            return str(ids)

    return ""


def _extract_validation_errors(trace: list[dict[str, Any]]) -> list[str]:
    errors: list[str] = []

    for ev in trace:
        if ev.get("event") == "validation_failed" and ev.get("error"):
            errors.append(str(ev["error"]))

        # Backward compatibility with older traces that used only status='retry'.
        elif ev.get("status") == "retry" and ev.get("error"):
            errors.append(str(ev["error"]))

    return errors


def _extract_final_error(trace: list[dict[str, Any]]) -> str | None:
    """Extract final non-validation failure reason, if any."""

    failure_events = {
        "retrieval_failed",
        "llm_timeout",
        "ollama_request_failed",
        "agent_logic_error",
        "max_retries_exceeded",
    }

    for ev in reversed(trace):
        if ev.get("event") in failure_events:
            if ev.get("error"):
                return str(ev["error"])
            return str(ev.get("event"))

    return None


def _extract_mode(trace: list[dict[str, Any]]) -> str:
    for ev in trace:
        m = ev.get("mode")
        if m:
            return str(m)
    return "validated"


def _extract_ttft(trace: list[dict[str, Any]]) -> float | None:
    """Time-to-first-token in seconds (stream mode only). None for validated."""

    for ev in trace:
        if ev.get("ttft_s") is not None:
            try:
                return float(ev["ttft_s"])
            except (TypeError, ValueError):
                return None
    return None


def _row_from_record(rec: dict[str, Any]) -> dict[str, Any]:
    trace = rec.get("trace", [])
    if not isinstance(trace, list):
        trace = []

    trace_events = [ev for ev in trace if isinstance(ev, dict)]
    validation_errors = _extract_validation_errors(trace_events)

    return {
        "timestamp": rec.get("timestamp"),
        "mode": _extract_mode(trace_events),
        "status": rec.get("status"),
        "total_latency_s": _extract_total_latency(trace_events),
        "ttft_s": _extract_ttft(trace_events),
        "chunk_count": _extract_chunk_count(trace_events),
        "retry_count": len(validation_errors),
        "validation_error_count": len(validation_errors),
        "first_validation_error": validation_errors[0] if validation_errors else None,
        "final_error": _extract_final_error(trace_events),
        "retrieved_chunk_ids": _extract_retrieved_chunk_ids(trace_events),
        "trace_event_count": len(trace_events),
    }


def load_runs() -> pd.DataFrame:
    """Load run-level telemetry from logs/runs.jsonl."""

    rows: list[dict[str, Any]] = []
    trace_path = Path(settings.TRACE_PATH)

    if not trace_path.exists():
        return pd.DataFrame(columns=EMPTY_COLUMNS)

    for line in trace_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        rec = _safe_json_loads(line)
        if rec is None:
            continue

        rows.append(_row_from_record(rec))

    if not rows:
        return pd.DataFrame(columns=EMPTY_COLUMNS)

    df = pd.DataFrame(rows)

    for col in EMPTY_COLUMNS:
        if col not in df.columns:
            df[col] = None

    # Keep numeric columns numeric for Plotly.
    numeric_cols = [
        "total_latency_s",
        "ttft_s",
        "chunk_count",
        "retry_count",
        "validation_error_count",
        "trace_event_count",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df[EMPTY_COLUMNS]


def build_summary_cards(df: pd.DataFrame) -> html.Div:
    total_runs = int(len(df))
    success_count = int((df["status"] == "success").sum()) if total_runs else 0
    failed_count = int((df["status"] == "failed").sum()) if total_runs else 0
    retry_runs = int((df["retry_count"].fillna(0) > 0).sum()) if total_runs else 0

    stream_runs = int((df["mode"] == "stream").sum()) if total_runs else 0
    validated_runs = int((df["mode"] == "validated").sum()) if total_runs else 0

    success_rate = round((success_count / total_runs) * 100, 1) if total_runs else 0.0
    avg_latency = (
        round(float(df["total_latency_s"].dropna().mean()), 2)
        if total_runs and df["total_latency_s"].notna().any()
        else None
    )
    p95_latency = (
        round(float(df["total_latency_s"].dropna().quantile(0.95)), 2)
        if total_runs and df["total_latency_s"].notna().any()
        else None
    )
    # TTFT only meaningful for stream-mode rows.
    ttft_series = df.loc[df["mode"] == "stream", "ttft_s"].dropna()
    avg_ttft = round(float(ttft_series.mean()), 2) if len(ttft_series) else None
    p95_ttft = round(float(ttft_series.quantile(0.95)), 2) if len(ttft_series) else None

    cards = [
        ("Total Runs", total_runs),
        ("Success Rate", f"{success_rate}%"),
        ("Successful", success_count),
        ("Failed", failed_count),
        ("Stream (Web)", stream_runs),
        ("Validated (CLI)", validated_runs),
        ("Runs With Retries", retry_runs),
        ("Avg TTFT (stream, s)", f"{avg_ttft}s" if avg_ttft is not None else "N/A"),
        ("P95 TTFT (stream, s)", f"{p95_ttft}s" if p95_ttft is not None else "N/A"),
        ("Avg End-to-End Latency (s)", f"{avg_latency}s" if avg_latency is not None else "N/A"),
        ("P95 End-to-End Latency (s)", f"{p95_latency}s" if p95_latency is not None else "N/A"),
    ]

    return html.Div(
        [
            html.Div(
                [
                    html.Div(label, className="kpi-label"),
                    html.Div(str(value), className="kpi-value"),
                ],
                className="kpi-card",
            )
            for label, value in cards
        ],
        className="kpi-grid",
    )


def _empty_fig(title: str):
    return px.histogram(pd.DataFrame({"empty": []}), x="empty", title=title)


def build_figures(df: pd.DataFrame):
    if not len(df):
        empty_titles = [
            "Outcome Mix by Mode \u2014 % of runs that succeeded vs. failed",
            "End-to-End Latency Distribution (seconds, retrieval + LLM + validation)",
            "Validation Retries per CLI Run (0 = passed schema on first attempt)",
            "Time to First Token \u2014 seconds until first streamed character (web/stream mode only)",
            "End-to-End Latency by Mode \u2014 box plot with median, p25/p75, and outliers (seconds)",
            "Top IRS Documents by Retrieval Frequency: chunks aggregated by source doc (top 10)",
        ]
        figs = [_empty_fig(t) for t in empty_titles]
        return tuple(figs)

    # ---- 1. Outcome mix: 100% stacked bar of success vs. failed by mode. ----
    # Better than grouped bars when one mode has zero failures (no missing-bar gaps).
    outcome = (
        df.groupby(["mode", "status"]).size().reset_index(name="count")
    )
    totals = outcome.groupby("mode")["count"].transform("sum")
    outcome["share"] = (outcome["count"] / totals * 100).round(1)
    status_fig = px.bar(
        outcome,
        x="mode",
        y="share",
        color="status",
        text=outcome["share"].astype(str) + "%",
        title="Outcome Mix by Mode: % of runs that succeeded vs. failed",
        labels={"share": "% of runs", "mode": "delivery mode"},
        color_discrete_map={"success": "#10b981", "failed": "#ef4444"},
    )
    status_fig.update_layout(barmode="stack", yaxis={"ticksuffix": "%"})
    status_fig.update_traces(textposition="inside", insidetextanchor="middle")

    # ---- 2. Latency histogram (kept; complements the box plot via shape view). ----
    latency_fig = px.histogram(
        df.dropna(subset=["total_latency_s"]),
        x="total_latency_s",
        color="mode",
        nbins=12,
        opacity=0.75,
        title="End-to-End Latency Distribution (seconds, retrieval + LLM + validation)",
        labels={"total_latency_s": "total latency (seconds)", "count": "# of runs", "mode": "delivery mode"},
    )
    latency_fig.update_layout(barmode="overlay")

    # ---- 3. Retries: bar chart of distinct integer retry counts. ----
    val_df = df[df["mode"] == "validated"].copy()
    if len(val_df):
        retry_counts = (
            val_df["retry_count"].fillna(0).astype(int).value_counts().sort_index()
        )
        retry_df = retry_counts.rename_axis("retries").reset_index(name="runs")
        retry_fig = px.bar(
            retry_df,
            x="retries",
            y="runs",
            text="runs",
            title="Validation Retries per CLI Run (0 = passed schema on first attempt)",
            labels={"retries": "# of retries before stop", "runs": "# of runs"},
        )
        retry_fig.update_xaxes(dtick=1, tick0=0)
        retry_fig.update_traces(textposition="outside")
    else:
        retry_fig = _empty_fig("Validation Retries per CLI Run (0 = passed schema on first attempt)")

    # ---- 4. TTFT distribution for stream mode (replaces useless scatter). ----
    # Answers the question users actually feel: "how long until I see something?"
    ttft_df = df[df["mode"] == "stream"].dropna(subset=["ttft_s"]).copy()
    if len(ttft_df):
        chunk_fig = px.histogram(
            ttft_df,
            x="ttft_s",
            nbins=15,
            title="Time to First Token: seconds until first streamed character (web/stream mode only)",
            labels={"ttft_s": "time to first token (seconds)", "count": "# of runs"},
        )
        median_ttft = float(ttft_df["ttft_s"].median())
        chunk_fig.add_vline(
            x=median_ttft,
            line_dash="dash",
            line_color=PRIMARY,
            annotation_text=f"median {median_ttft:.2f}s",
            annotation_position="top right",
        )
    else:
        chunk_fig = _empty_fig("Time to First Token: seconds until first streamed character (web/stream mode only)")

    # ---- 5. Latency box plot by mode (p50 / p95 / outliers). ----
    lat_df = df.dropna(subset=["total_latency_s"]).copy()
    timeline_fig = px.box(
        lat_df,
        x="mode",
        y="total_latency_s",
        color="mode",
        points="all",
        title="End-to-End Latency by Mode: box plot with median, p25/p75, and outliers (seconds)",
        labels={"total_latency_s": "total latency (seconds)", "mode": "delivery mode"},
    )
    timeline_fig.update_traces(boxmean=True)
    timeline_fig.update_layout(showlegend=False)

    # ---- 6. Top retrieved chunks (value KPI). ----
    ids_series = (
        df["retrieved_chunk_ids"]
        .dropna()
        .astype(str)
        .str.split(", ")
        .explode()
        .str.strip()
    )
    ids_series = ids_series[ids_series != ""]
    if len(ids_series):
        # Aggregate to document level so the axis is human-readable.
        # Chunk IDs look like: irs_2025_publication_519_p050_c001
        # Strip the 'irs_2025_' prefix and the trailing '_pNNN_cNNN' page/chunk suffix.
        doc_keys = (
            ids_series.str.replace(r"^irs_2025_", "", regex=True)
            .str.replace(r"_p\d+_c\d+$", "", regex=True)
        )
        top_docs = (
            doc_keys.value_counts()
            .head(10)
            .rename_axis("document")
            .reset_index(name="count")
        )
        top_chunks_fig = px.bar(
            top_docs,
            x="count",
            y="document",
            orientation="h",
            text="count",
            title="Top IRS Documents by Retrieval Frequency: chunks aggregated by source doc (top 10)",
            labels={
                "count": "# of chunks retrieved (across all runs)",
                "document": "IRS document",
            },
        )
        top_chunks_fig.update_yaxes(
            autorange="reversed",
            automargin=True,
            title_standoff=25,
            ticks="outside",
            ticklen=8,
            tickcolor="rgba(0,0,0,0)",  # invisible tick marks, but ticklen still pads
        )
        top_chunks_fig.update_traces(textposition="outside")
        top_chunks_fig.update_layout(margin={"l": 230, "r": 40, "t": 60, "b": 50})
    else:
        top_chunks_fig = _empty_fig("Top IRS Documents by Retrieval Frequency: chunks aggregated by source doc (top 10)")

    return status_fig, latency_fig, retry_fig, chunk_fig, timeline_fig, top_chunks_fig


def serve_layout():
    df = load_runs()

    (
        status_fig,
        latency_fig,
        retry_fig,
        chunk_fig,
        timeline_fig,
        top_chunks_fig,
    ) = build_figures(df)

    recent_df = df.tail(25).copy()
    # Compact timestamp display: "YYYY-MM-DD HH:MM" instead of full ISO.
    if "timestamp" in recent_df.columns:
        recent_df["timestamp"] = (
            pd.to_datetime(recent_df["timestamp"], errors="coerce")
            .dt.strftime("%Y-%m-%d %H:%M")
        )

    def chart(fig):
        return html.Div(dcc.Graph(figure=fig, config={"displayModeBar": False}), className="chart-card")

    def section(title, children, full=False):
        grid_cls = "chart-grid full" if full else "chart-grid"
        return html.Div(
            [
                html.Div(title, className="section-head"),
                html.Div(children, className=grid_cls),
            ]
        )

    table_style_cell = {
        "textAlign": "left",
        "whiteSpace": "normal",
        "height": "auto",
        "fontFamily": "Inter, system-ui, sans-serif",
        "fontSize": "13px",
        "padding": "10px",
        "maxWidth": "420px",
        "border": f"1px solid {BORDER}",
        "color": TEXT,
    }
    table_style_header = {
        "fontWeight": "700",
        "backgroundColor": SURFACE_2,
        "color": TEXT,
        "border": f"1px solid {BORDER}",
        "textTransform": "uppercase",
        "fontSize": "11px",
        "letterSpacing": "0.5px",
    }

    return html.Div(
        [
            # Persists user's theme choice across reloads (Light = default).
            dcc.Store(id="theme-store", storage_type="local"),

            # --------- Header ---------
            html.Div(
                [
                    html.Div(
                        [
                            html.H1("TaxHarbor Dashboard"),
                            html.Div(
                                [
                                    html.Button("Light", id="light-btn", n_clicks=0, className="theme-btn"),
                                    html.Button("Dark", id="dark-btn", n_clicks=0, className="theme-btn"),
                                ],
                                className="theme-toggle",
                            ),
                        ],
                        className="dash-header-row",
                    ),
                    html.Div(
                        [
                            html.Span("Box 6 ", className="pill"),
                            "telemetry. ",
                            html.Span("stream", className="pill"),
                            " = Streamlit web UI (latency = time-to-first-token). ",
                            html.Span("validated", className="pill"),
                            " = CLI strict-JSON path with retry loop.",
                        ],
                        className="subtitle",
                    ),
                ],
                className="dash-header",
            ),

            # --------- Section 1: Overview KPIs ---------
            html.Div("Overview", className="section-head"),
            build_summary_cards(df),

            # --------- Section 2: Performance ---------
            section("Performance", [chart(latency_fig), chart(timeline_fig)]),

            # --------- Section 3: Reliability ---------
            section("Reliability", [chart(status_fig), chart(retry_fig)]),

            # --------- Section 4: Retrieval (TTFT + top docs side-by-side) ---------
            section("Retrieval", [chart(chunk_fig), chart(top_chunks_fig)]),

            # --------- Section 5: Recent Runs ---------
            html.Div("Recent Runs", className="section-head"),
            html.Div(
                dash_table.DataTable(
                    data=recent_df.to_dict("records"),
                    columns=[{"name": col, "id": col} for col in recent_df.columns],
                    page_size=10,
                    sort_action="native",
                    filter_action="native",
                    style_table={"overflowX": "auto"},
                    style_cell=table_style_cell,
                    style_cell_conditional=[
                        {"if": {"column_id": "timestamp"}, "minWidth": "140px", "whiteSpace": "nowrap"},
                        {"if": {"column_id": "mode"}, "minWidth": "80px", "whiteSpace": "nowrap"},
                        {"if": {"column_id": "status"}, "minWidth": "80px", "whiteSpace": "nowrap"},
                    ],
                    style_header=table_style_header,
                    style_data_conditional=[
                        {"if": {"filter_query": '{status} = "failed"'}, "backgroundColor": "#fef2f2"},
                        {"if": {"filter_query": '{mode} = "stream"'}, "borderLeft": f"3px solid {PRIMARY}"},
                    ],
                ),
                className="dash-table-wrap",
            ),

            # --------- Section 6: Validation Failures ---------
            html.Div("Validation Failures (CLI mode only)", className="section-head"),
            html.Div(
                dash_table.DataTable(
                    data=df[df["validation_error_count"].fillna(0) > 0]
                    .tail(25)
                    .to_dict("records"),
                    columns=[
                        {"name": "timestamp", "id": "timestamp"},
                        {"name": "status", "id": "status"},
                        {"name": "retry_count", "id": "retry_count"},
                        {"name": "first_validation_error", "id": "first_validation_error"},
                        {"name": "retrieved_chunk_ids", "id": "retrieved_chunk_ids"},
                    ],
                    page_size=10,
                    style_table={"overflowX": "auto"},
                    style_cell={**table_style_cell, "maxWidth": "520px"},
                    style_header=table_style_header,
                ),
                className="dash-table-wrap",
            ),

            # --------- Footer ---------
            html.Div(
                [
                    "Reads ",
                    html.Span("logs/runs.jsonl", className="pill"),
                    " written by both run() and run_stream() in src/v3_0_chat_agent.py. ",
                    "Refresh this page to reload the latest runs.",
                ],
                className="dash-footer",
            ),
        ],
        id="page-wrapper",
        className="dash-page",
    )


app = Dash(
    __name__,
    title="TaxHarbor Dashboard",
    assets_folder="assets",
    update_title=None,
)
app.layout = serve_layout


# -------- Theme toggle: Light <-> Dark, persisted in browser localStorage. --------
@app.callback(
    Output("theme-store", "data"),
    Input("light-btn", "n_clicks"),
    Input("dark-btn", "n_clicks"),
    prevent_initial_call=True,
)
def _set_theme(_light_n, _dark_n):
    return {"theme": "Dark" if ctx.triggered_id == "dark-btn" else "Light"}


@app.callback(
    Output("page-wrapper", "className"),
    Input("theme-store", "data"),
)
def _apply_theme_class(data):
    theme = (data or {}).get("theme", "Light")
    return "dash-page dark" if theme == "Dark" else "dash-page"


if __name__ == "__main__":
    # debug=False avoids the slow hot-reloader / "Loading..." stall.
    # debug=False keeps Dash's "Loading..." overlay from stalling on slow first paint.
    # Hot-reload is enabled separately so saving a .py edit auto-refreshes the browser
    # without us having to re-run launch.py every time.
    app.run(
        debug=False,
        host="127.0.0.1",
        port=8050,
        dev_tools_hot_reload=True,
    )