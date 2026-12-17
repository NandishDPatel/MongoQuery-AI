"""Token usage: what each answered question cost, and how the two modes compare.

Numbers are the provider's own usage reports, logged once per question when its query runs successfully.
They live in the session (st.session_state.usage_log), so they reset when the browser session ends.
"""

import pandas as pd
import streamlit as st

MODE_LABELS = {"normal": "⚡ Normal", "hybrid": "🔀 Hybrid"}
ROUTE_LABELS = {"memory": "memory: same question (no LLM)", "reused": "memory: similar question reused (no LLM)",
                "steps": "4 steps", "normal": "1 call"}
BAR_COLOR = "#386641"  # the theme's primary colour: one series, so one colour


def _log() -> list[dict]:
    return st.session_state.get("usage_log", [])


def render_usage_sidebar():
    log = _log()
    st.sidebar.markdown("**Tokens this session**")
    if not log:
        st.sidebar.caption("No answered questions yet.")
        return
    total = sum(r["total_tokens"] for r in log)
    st.sidebar.markdown(f"{total:,} tokens · {len(log)} answered question{'s' if len(log) != 1 else ''}")
    st.sidebar.caption("Details in the 📊 Token usage tab.")


def summary_by_mode(log: list[dict]) -> pd.DataFrame:
    rows = []
    for mode, label in MODE_LABELS.items():
        runs = [r for r in log if r["mode"] == mode]
        if not runs:
            continue
        n = len(runs)
        rows.append({
            "Mode": label,
            "Answered": n,
            "Avg tokens / answer": round(sum(r["total_tokens"] for r in runs) / n),
            "Avg LLM calls": round(sum(r["calls"] for r in runs) / n, 1),
            "Avg input": round(sum(r["input_tokens"] for r in runs) / n),
            "Avg output": round(sum(r["output_tokens"] for r in runs) / n),
            "Avg LLM time (s)": round(sum(r["llm_seconds"] for r in runs) / n, 1),
            "Total tokens": sum(r["total_tokens"] for r in runs),
        })
    return pd.DataFrame(rows)


def render_usage_tab():
    st.markdown(
        "Exact token counts reported by the model provider for every **answered** question "
        "(its query was written and ran without error). **Input** is the prompt: schema, instructions and examples. "
        "**Output** includes the model's hidden reasoning. Failed attempts and retries are included, because they cost "
        "tokens too."
    )
    log = _log()
    if not log:
        st.info("No answered questions yet. Ask a question in the Chat tab and run its query. Use the "
                "**Ask with …** buttons under an answer to ask the same question in another mode and compare.")
        _render_explainer()
        return

    summary = summary_by_mode(log)

    # Headline: average tokens per answered question, one tile per mode (fixed order).
    tiles = st.columns(len(MODE_LABELS))
    by_mode = {row["Mode"]: row for row in summary.to_dict("records")}
    for col, label in zip(tiles, MODE_LABELS.values()):
        row = by_mode.get(label)
        col.metric(f"{label}: avg tokens per answer", f"{row['Avg tokens / answer']:,}" if row else "–",
                   help=f"Over {row['Answered']} answered question(s)" if row else "No answered questions in this mode yet")

    if len(summary) > 1:
        st.markdown("**Average tokens per answered question**")
        chart = summary.set_index("Mode")[["Avg tokens / answer"]]
        st.bar_chart(chart, horizontal=True, color=BAR_COLOR, height=60 + 45 * len(summary),
                     x_label="Tokens per answer", y_label="")

    st.markdown("**By mode**")
    st.dataframe(summary, hide_index=True, width="stretch")

    st.markdown("**Every answered question**")
    st.dataframe(pd.DataFrame([{
        "Question": r["question"],
        "Mode": MODE_LABELS[r["mode"]],
        "Route": ROUTE_LABELS.get(r["route"], r["route"]) + (" · ≈ estimated" if r.get("estimated_calls") else ""),
        "LLM calls": r["calls"],
        "Input": r["input_tokens"],
        "Output": r["output_tokens"],
        "Total tokens": r["total_tokens"],
        "Models": ", ".join(f"{m.split('/')[-1]}: {u['total_tokens']:,}" for m, u in r["by_model"].items()) or "–",
        "LLM time (s)": r["llm_seconds"],
    } for r in reversed(log)]), hide_index=True, width="stretch")

    if any(r.get("estimated_calls") for r in log):
        st.caption("≈ estimated: Groq rejected a reply as invalid JSON and sent no usage report for that call "
                   "(the app repaired the reply). Its input is estimated from the prompt length; its output is unknown.")
    if st.button("Reset usage log", type="tertiary"):
        st.session_state.usage_log = []
        st.rerun()
    _render_explainer()


def _render_explainer():
    with st.expander("Why the modes cost different amounts"):
        st.markdown(
            "- **⚡ Normal** sends the whole schema (all collections) with every question: one call, large prompt.\n"
            "- **🔀 Hybrid** first checks its memory of verified queries: the same question costs **0 tokens**, and "
            "a similar saved one can be reused for 0 tokens too. Otherwise it runs four calls (intent, collections, "
            "columns, query) and you review each step. Each call reads only what it needs: the collections agent "
            "reads short summaries of the shortlisted collections, the columns agent only the chosen collections, "
            "the query writer only the chosen columns.\n\n"
            "On a small database a new question costs more in Hybrid (four calls) than in Normal. Hybrid wins on "
            "repeated questions, and as the database grows: with hundreds of collections, Normal's single prompt "
            "becomes huge while each Hybrid step stays small. Save good answers with **Save as verified example** "
            "so Hybrid can reuse them."
        )
