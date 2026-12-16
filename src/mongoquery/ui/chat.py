"""The Chat tab.

Two modes, chosen above the examples:

- ⚡ Normal: one LLM call writes the query from the question and the full schema.
- 🔀 Hybrid: memory first, then four agents, and the user reviews each one before the next runs:
    ⓪ memory                   (same question saved before: reuse its query, 0 tokens;
                                similar ones saved: offer to reuse one, or continue)
    ① understand the question (may ask a clarifying question back)
    ② choose collections       (a local search shortlists candidates, the agent picks as many as the
                                question needs; user can add / remove any collection)
    ③ choose columns           (as many as needed; user can add / remove, or give more context and re-pick)
    ④ write the query          (checked against the chosen columns, guided by similar verified examples)

The query is always shown first and only runs when the user clicks Run. Every answer shows the exact
tokens it used; successful answers are logged for the Token usage tab.
Answers are listed newest first. Only the newest one can be edited; older ones keep a read-only trail.
"""

import json

import pandas as pd
import streamlit as st

from mongoquery.db import MAX_RESULTS
from mongoquery.llm import choose_collections, choose_fields, task_text, understand_intent, write_query
from mongoquery.llm.usage import merge_usage
from mongoquery.metadata import (
    collection_names,
    field_description,
    leaf_paths,
    load_database_metadata,
    required_paths,
)
from mongoquery.services import execute, run_step, shell_query, with_clarifications
from mongoquery.services.hybrid import check_memory

MODES = {"normal": "⚡ Normal", "hybrid": "🔀 Hybrid"}
MODE_HELP = {
    "normal": "One LLM call with the whole database schema. Fast and simple.",
    "hybrid": "Checks memory of verified queries first (a saved question costs 0 tokens). Otherwise four agents "
              "(intent → collections → columns → query) pick as many collections and columns as the question "
              "needs, and you review each step.",
}
EXAMPLES = [
    "Top 10 sellers by revenue",
    "How many orders were delivered late in 2018?",
    "Average delivery days by customer state",
    "Monthly revenue in 2017",
    "Most popular payment types",
    "1-star reviews that mention 'atraso'",
]
MAX_CLARIFY_ROUNDS = 2
# Later stages have higher numbers; a step's summary is shown once the entry has moved past it.
STAGE_ORDER = {"start": 0, "similar": 0, "clarify": 1, "intent": 1, "collections": 2, "fields": 3,
               "clarify_query": 4, "query": 4, "stopped": 5}
LATER_DATA = {  # what to clear when the user goes back to a step
    "intent": ["collections", "chosen_collections", "selection", "final_selection", "query", "result"],
    "collections": ["selection", "final_selection", "query", "result"],
    "fields": ["query", "result"],
}
STEP_LABELS = {"memory": "⓪ Memory", "intent": "① Intent", "collections": "② Collections", "fields": "③ Columns", "query": "④ Query",
               "fix": "Fix query"}


# ---------- state ----------

def _new_entry(question: str, mode: str) -> dict:
    st.session_state.next_id = st.session_state.get("next_id", 0) + 1
    return {
        "id": st.session_state.next_id, "question": question, "mode": mode,
        "stage": "start", "rev": 0, "memory": None, "shortlist": None, "clarifications": [], "must_decide": False, "intent": None, "task": "",
        "assumptions": [], "collections": None, "chosen_collections": None, "selection": None, "field_notes": "",
        "extra_context": "", "final_selection": None, "query": None, "result": None,
        "error": None, "raw": "", "stop_reason": "", "seconds": {}, "usage": {}, "logged": False, "saved": False,
    }


def _key(entry, name):
    # rev changes whenever an agent produces new output, so widgets pick up the new defaults.
    return f"e{entry['id']}-r{entry['rev']}-{name}"


def _accept(entry, name, step):
    """Record a step's outcome and the tokens it used (failed attempts cost tokens too).
    Returns the step's value, or None if it failed (the error is kept on the entry)."""
    entry["usage"][name] = merge_usage(entry["usage"].get(name), step["usage"])
    entry["seconds"][name] = round(entry["seconds"].get(name, 0) + step["seconds"], 1)
    if not step["ok"]:
        entry["error"], entry["raw"] = step["error"], step.get("raw", "")
        return None
    entry["error"], entry["raw"] = None, ""
    entry["rev"] += 1
    return step["value"]


def _task(entry) -> str:
    text = task_text(entry["task"] or entry["question"], entry["assumptions"])
    if entry["extra_context"]:
        text += f"\nAdditional context from the user: {entry['extra_context']}"
    return text


def total_usage(entry) -> dict:
    return merge_usage(*entry["usage"].values())


# ---------- actions (each runs one agent and moves the entry on) ----------

def _do_memory(entry, ctx):
    """Hybrid ⓪: reuse a saved query for the same question, offer similar ones, or start the steps."""
    entry["usage"]["memory"] = merge_usage()  # a local lookup: no LLM tokens
    try:
        entry["memory"] = check_memory(entry["question"], ctx["hybrid"]().store)
    except Exception as e:  # embedding model missing or failed to load: run the steps without memory
        entry["memory"] = {"exact": None, "similar": [], "examples": [], "unavailable": str(e)}
    if hit := entry["memory"]["exact"]:
        _use_saved(entry, hit["question"], hit["plan"], hit["source"], "memory")
    elif entry["memory"]["similar"]:
        entry["stage"] = "similar"
    else:
        _do_intent(entry, ctx)


def _use_saved(entry, question, plan, source, kind, similarity=None):
    """Answer with a verified query from memory (kind "memory": same question; "reused": a similar one)."""
    entry["query"] = {"plan": plan, "warnings": [], "attempts": 0, "clarifying_question": "", "options": [],
                      "shell": shell_query(plan),
                      "route": {"kind": kind, "memory_question": question, "memory_source": source,
                                "similarity": similarity}}
    entry["result"], entry["stage"] = None, "query"
    entry["rev"] += 1


def _run_steps_instead(entry, ctx):
    entry["query"] = entry["result"] = None
    entry["logged"] = entry["saved"] = False
    _do_intent(entry, ctx)


def _do_intent(entry, ctx, must_decide=False):
    must_decide = must_decide or len(entry["clarifications"]) >= MAX_CLARIFY_ROUNDS
    with st.spinner("① Understanding the question…"):
        step = run_step(understand_intent, entry["question"], ctx["llm"], entry["clarifications"],
                        must_decide=must_decide)
    intent = _accept(entry, "intent", step)
    if intent is None:
        return
    entry["intent"] = intent
    entry["stage"] = {"clear": "intent", "needs_clarification": "clarify", "out_of_scope": "stopped"}[intent["status"]]
    if intent["status"] == "out_of_scope":
        entry["stop_reason"] = intent["reason"] or "This question can't be answered from the database."


def _do_collections(entry, ctx):
    candidates = None
    try:  # local embedding shortlist (no LLM tokens); without it the agent reads every collection
        found = ctx["hybrid"]().shortlist.shortlist(_task(entry))
        entry["shortlist"] = {"collections": found.collections, "scores": found.scores}
        candidates = found.collections
    except Exception:
        entry["shortlist"] = None
    with st.spinner("② Choosing collections…"):
        step = run_step(choose_collections, _task(entry), ctx["llm"], candidates)
    if (collections := _accept(entry, "collections", step)) is not None:
        entry["collections"], entry["stage"] = collections, "collections"


def _do_fields(entry, ctx):
    with st.spinner("③ Choosing columns…"):
        step = run_step(choose_fields, _task(entry), entry["chosen_collections"], ctx["llm"],
                        entry["extra_context"])
    if (value := _accept(entry, "fields", step)) is not None:
        selection, notes = value
        required = required_paths(entry["chosen_collections"])
        entry["selection"] = {n: sorted(selection[n] | required[n]) for n in entry["chosen_collections"]}
        entry["field_notes"], entry["stage"] = notes, "fields"


def _do_query(entry, ctx, fix=False):
    fix_kwargs = {"previous": entry["query"]["plan"], "error": entry["result"]["error"]} if fix else {}
    mode = entry["mode"]
    if mode == "normal":
        request = with_clarifications(entry["question"], entry["clarifications"], entry["must_decide"])
        selection, examples = None, None
    else:
        request = f"{entry['question']}\nTask: {_task(entry)}"
        # A query reused from memory has no step selection: fixing it uses the whole schema.
        selection = {n: set(p) for n, p in entry["final_selection"].items()} if entry["final_selection"] else None
        examples = (entry["memory"] or {}).get("examples")
    with st.spinner("Fixing the query…" if fix else "Writing the query…"):
        step = run_step(write_query, request, ctx["llm"], selection, examples=examples, **fix_kwargs)
    if (query := _accept(entry, "fix" if fix else "query", step)) is None:
        return
    query["shell"] = shell_query(query["plan"])
    entry["query"], entry["result"] = query, None
    if query["plan"]["collection"] is not None:
        entry["stage"] = "query"
    elif query.get("clarifying_question") and mode == "normal" and len(entry["clarifications"]) < MAX_CLARIFY_ROUNDS:
        entry["stage"] = "clarify_query"
    else:
        entry["stage"] = "stopped"
        entry["stop_reason"] = query["plan"]["explanation"] or "This question can't be answered from the database."


def _go_back(entry, stage):
    for name in LATER_DATA[stage]:
        entry[name] = None
    entry["stage"], entry["error"] = stage, None


def _edit_button(entry, stage, active):
    if active and STAGE_ORDER[entry["stage"]] > STAGE_ORDER[stage] and entry["stage"] != "stopped":
        if st.button("Edit", key=_key(entry, f"edit-{stage}"), type="tertiary", icon=":material/edit:"):
            _go_back(entry, stage)
            st.rerun()


def _log_success(entry):
    """Record a successfully answered question once, for the Token usage tab."""
    if entry["logged"]:
        return
    entry["logged"] = True
    usage = total_usage(entry)
    route = ((entry["query"] or {}).get("route") or {}).get("kind") or ("steps" if entry["mode"] == "hybrid" else "normal")
    st.session_state.setdefault("usage_log", []).append({
        "question": entry["question"], "mode": entry["mode"], "route": route,
        **usage["total"], "by_model": usage["by_model"],
        "llm_seconds": round(sum(entry["seconds"].values()), 1),
    })


# ---------- results ----------

def _to_table(documents, plan):
    """Flatten documents for display: nested objects become dotted columns, lists become text."""
    keep_id = plan["operation"] == "aggregate" or bool(plan["projection"].get("_id"))
    rows = [{k: v for k, v in d.items() if k != "_id" or keep_id} for d in documents]
    df = pd.json_normalize(rows)

    def cell(value):
        if isinstance(value, list):
            if all(not isinstance(x, (dict, list)) for x in value):
                return ", ".join(map(str, value))
            return json.dumps(value, ensure_ascii=False, default=str)
        return value

    return df.apply(lambda col: col.map(cell))


def _facet_sections(documents):
    """{name: rows} if the result is one document whose fields are all lists of documents (a $facet), else None."""
    if len(documents) != 1 or not documents[0]:
        return None
    doc = {k: v for k, v in documents[0].items() if k != "_id"}
    if doc and all(isinstance(v, list) and all(isinstance(x, dict) for x in v) for v in doc.values()):
        return doc
    return None


def _render_result(entry, ctx):
    result, plan = entry["result"], entry["query"]["plan"]
    if not result["ok"]:
        st.error(result["error"])
        if st.button("Fix query", key=_key(entry, "fix"), icon=":material/build:",
                     help="Send the error back to the model and ask for a corrected query."):
            _do_query(entry, ctx, fix=True)
            st.rerun()
        return
    if "count" in result:
        st.metric("Matching documents", f"{result['count']:,}")
        st.caption(f"Ran in {result['seconds']}s")
    else:
        documents = result["documents"]
        st.caption(f"{len(documents)} row{'s' if len(documents) != 1 else ''} · ran in {result['seconds']}s")
        if not documents:
            st.info("No documents matched this query.")
        elif sections := _facet_sections(documents):
            # A $facet returns one document holding several result lists: show each as its own table.
            for name, rows in sections.items():
                st.markdown(f"**{name.replace('_', ' ').capitalize()}** · {len(rows)} row{'s' if len(rows) != 1 else ''}")
                st.dataframe(_to_table(rows, plan), hide_index=True, width="stretch")
        else:
            st.dataframe(_to_table(documents, plan), hide_index=True, width="stretch")
        if result["truncated"]:
            st.caption(f"Showing the first {MAX_RESULTS} results.")
        if documents:
            with st.expander("Raw JSON"):
                st.json(json.loads(json.dumps(documents, default=str)), expanded=2)
    _render_save_example(entry, ctx)


def _render_save_example(entry, ctx):
    """Let the user confirm a good answer; hybrid mode then reuses it (memory) or adapts it (examples)."""
    route = entry["query"].get("route") or {}
    if route.get("kind") in ("memory", "reused"):
        return
    if entry["saved"]:
        st.caption("👍 Saved as a verified example. Hybrid mode will answer this question from memory next time.")
        return
    if st.button("Save as verified example", key=_key(entry, "save"), icon=":material/thumb_up:", type="tertiary",
                 help="Is this the right answer? Saving it lets Hybrid mode reuse it for free, and offer it or "
                      "use it as a guide for similar questions."):
        try:
            added = ctx["hybrid"]().store.add(entry["question"], entry["query"]["plan"])
        except Exception as e:
            st.error(f"Couldn't save the example: {e}")
            return
        entry["saved"] = True
        st.toast("Saved as a verified example." if added else "This question is already in memory.")
        st.rerun()


def _render_query(entry, db, ctx, boxed):
    query = entry["query"]
    plan = query["plan"]
    with st.container(border=boxed):
        if boxed:
            st.markdown("**④ Query**")
        if query.get("route"):
            _render_route(query["route"])
        elif entry["mode"] == "hybrid" and (examples := (entry["memory"] or {}).get("examples")):
            st.caption("Guided by verified examples of similar questions: "
                       + " · ".join(f"“{ex['question']}”" for ex in examples))
        if plan["explanation"]:
            st.markdown(plan["explanation"])
        if query["warnings"]:
            st.warning("This query uses fields outside the schema it was given: "
                       + ", ".join(f"`{w}`" for w in query["warnings"]) + ". Check it before running.")
        st.code(query["shell"], language="javascript", wrap_lines=True)
        st.caption(f"Collection **{plan['collection']}** · {plan['operation']}"
                   + (" · fixed on the second try" if query["attempts"] > 1 else ""))
        label = "Run again" if entry["result"] else "Run query"
        if st.button(label, key=_key(entry, "run"), type="secondary" if entry["result"] else "primary",
                     icon=":material/play_arrow:"):
            with st.spinner("Running on MongoDB…"):
                entry["result"] = execute(db, plan)
            if entry["result"]["ok"]:
                _log_success(entry)
            st.rerun()
        if entry["result"]:
            _render_result(entry, ctx)


def _render_route(route):
    """Where a Hybrid answer came from when no LLM wrote it: the same saved question, or a similar one."""
    source = "a seed example" if route["memory_source"] == "seed" else "an example you saved"
    if route["kind"] == "memory":
        st.success(f"🧠 Answered from memory: same question as {source} (“{route['memory_question']}”). "
                   "No LLM call.", icon=":material/memory:")
    else:
        st.success(f"🧠 Reused the verified query of a similar question, {source} (“{route['memory_question']}”, "
                   f"similarity {route['similarity']:.2f}). No LLM call. Check it matches your question; "
                   "if not, run the steps.", icon=":material/memory:")


def _render_usage(entry):
    """Exact tokens this answer used, from the provider's usage reports."""
    if not entry["usage"]:
        return
    usage = total_usage(entry)
    total = usage["total"]
    if total["calls"] == 0:
        st.caption("🔢 **0 tokens** · no LLM call")
        return
    models = " · ".join(f"{m.split('/')[-1]}: {u['total_tokens']:,}" for m, u in usage["by_model"].items())
    approx = "≈" if total.get("estimated_calls") else ""
    st.caption(f"🔢 **{approx}{total['total_tokens']:,} tokens** · {total['calls']} LLM call{'s' if total['calls'] != 1 else ''}"
               f" · input {total['input_tokens']:,} / output {total['output_tokens']:,} "
               f"(reasoning {total['reasoning_tokens']:,}) · {models}"
               + (" · ≈ includes an estimate for a call the provider rejected" if approx else ""))
    if len(entry["usage"]) > 1:
        with st.expander("Tokens per step"):
            st.dataframe(pd.DataFrame([
                {"Step": STEP_LABELS.get(name, name), "Calls": u["total"]["calls"],
                 "Input": u["total"]["input_tokens"], "Output": u["total"]["output_tokens"],
                 "Total": u["total"]["total_tokens"], "Seconds": entry["seconds"].get(name, 0)}
                for name, u in entry["usage"].items()
            ]), hide_index=True, width="stretch")


def _render_clarify(entry, ctx, question, options, on_answer, on_decide):
    st.info(question, icon=":material/help:")
    choice = None
    if options:
        choice = st.pills("Suggested answers", options, key=_key(entry, "opt"), label_visibility="collapsed")
    typed = st.text_input("Your answer", key=_key(entry, "answer"), placeholder="Or type your own answer")
    left, right = st.columns([1, 3])
    if left.button("Answer", key=_key(entry, "answer-btn"), type="primary"):
        answer = typed.strip() or choice
        if answer:
            entry["clarifications"].append({"question": question, "answer": answer})
            on_answer()
            st.rerun()
        st.warning("Pick a suggested answer or type your own.")
    if right.button("Let the assistant decide", key=_key(entry, "decide"), type="tertiary"):
        on_decide()
        st.rerun()


# ---------- hybrid steps ----------

def _render_intent_step(entry, ctx, active):
    stage, intent = entry["stage"], entry["intent"]
    with st.container(border=active):
        st.markdown("**① Understanding the question**")
        for c in entry["clarifications"]:
            st.markdown(f"_{c['question']}_ → **{c['answer']}**")

        if active and stage == "clarify":
            _render_clarify(entry, ctx, intent["clarifying_question"], intent["options"],
                            on_answer=lambda: _do_intent(entry, ctx),
                            on_decide=lambda: _do_intent(entry, ctx, must_decide=True))

        elif active and stage == "intent":
            st.caption("Check how the question was understood. Edit anything that's wrong, then continue.")
            task = st.text_area("Task", value=intent["task"], key=_key(entry, "task"), height=90)
            assumptions = st.text_area("Assumptions (one per line)", value="\n".join(intent["assumptions"]),
                                       key=_key(entry, "assumptions"), height=90)
            if st.button("Continue: choose collections", key=_key(entry, "to-collections"), type="primary",
                         icon=":material/arrow_forward:"):
                entry["task"] = task.strip() or entry["question"]
                entry["assumptions"] = [a.strip(" -•\t") for a in assumptions.splitlines() if a.strip(" -•\t")]
                _do_collections(entry, ctx)
                st.rerun()

        elif entry["task"]:
            st.markdown(f"**Task:** {entry['task']}")
            if entry["assumptions"]:
                st.markdown("\n".join(f"- {a}" for a in entry["assumptions"]))
            _edit_button(entry, "intent", active)


def _render_collections_step(entry, ctx, active):
    with st.container(border=active):
        st.markdown("**② Collections**")
        if active and entry["stage"] == "collections":
            if shortlist := entry["shortlist"]:
                left_out = [n for n in collection_names() if n not in shortlist["collections"]]
                st.caption(f"Local search shortlisted {len(shortlist['collections'])} of {len(collection_names())} "
                           "collections for the agent (no tokens)"
                           + (f"; left out: {', '.join(left_out)}." if left_out else "."))
            if entry["collections"]:
                st.markdown("\n".join(f"- **{c['name']}**: {c['reason'] or 'suggested'}" for c in entry["collections"]))
            else:
                st.warning("The agent found no collection that holds this data. Pick collections yourself, "
                           "or edit the task.")
            chosen = st.multiselect("Collections to use", collection_names(),
                                    default=[c["name"] for c in entry["collections"]], key=_key(entry, "cols"))
            if st.button("Continue: choose columns", key=_key(entry, "to-fields"), type="primary",
                         icon=":material/arrow_forward:", disabled=not chosen):
                entry["chosen_collections"] = [n for n in collection_names() if n in chosen]
                _do_fields(entry, ctx)
                st.rerun()
        else:
            reasons = {c["name"]: c["reason"] for c in entry["collections"] or []}
            st.markdown("\n".join(
                f"- **{n}**" + (f": {reasons[n]}" if reasons.get(n) else "" if n in reasons else " (added by you)")
                for n in entry["chosen_collections"]
            ))
            _edit_button(entry, "collections", active)


def _render_fields_step(entry, ctx, active):
    with st.container(border=active):
        st.markdown("**③ Columns**")
        if not (active and entry["stage"] == "fields"):
            for name, paths in entry["final_selection"].items():
                st.markdown(f"**{name}**: " + ", ".join(f"`{p}`" for p in paths))
            _edit_button(entry, "fields", active)
            return

        if entry["field_notes"]:
            st.caption(entry["field_notes"])
        required = required_paths(entry["chosen_collections"])
        picked = {}
        for name in entry["chosen_collections"]:
            options = [p for p in leaf_paths(name) if p not in required[name]]
            st.markdown(f"**{name}** · always included: " + ", ".join(f"`{p}`" for p in sorted(required[name])))
            picked[name] = st.multiselect(
                f"Columns from {name}", options, default=[p for p in entry["selection"][name] if p in options],
                key=_key(entry, f"fields-{name}"), label_visibility="collapsed", placeholder="Add columns…",
            )
        with st.expander("What these columns mean"):
            st.dataframe(pd.DataFrame([
                {"Collection": n, "Column": p, "Picked": p in picked[n] or p in required[n],
                 "Description": field_description(n, p)}
                for n in entry["chosen_collections"] for p in leaf_paths(n)
            ]), hide_index=True, width="stretch")

        extra = st.text_input("More context (optional)", value=entry["extra_context"], key=_key(entry, "extra"),
                              placeholder="e.g. only delivered orders, show the customer's city too")
        left, right = st.columns(2)
        if left.button("Re-pick columns with this context", key=_key(entry, "repick"),
                       icon=":material/refresh:", disabled=not extra.strip()):
            entry["extra_context"] = extra.strip()
            _do_fields(entry, ctx)
            st.rerun()
        if right.button("Continue: write the query", key=_key(entry, "to-query"), type="primary",
                        icon=":material/arrow_forward:"):
            entry["extra_context"] = extra.strip()
            entry["final_selection"] = {n: sorted(set(picked[n]) | required[n]) for n in entry["chosen_collections"]}
            _do_query(entry, ctx)
            st.rerun()


def _render_similar(entry, ctx, active):
    """Hybrid ⓪: similar verified questions exist. Reuse one (0 tokens) or run the steps."""
    offers = entry["memory"]["similar"]
    if not active:
        st.caption("🧠 Similar saved questions were found; this question was not continued.")
        return
    st.info("🧠 Similar questions were answered and verified before. Reuse one of their queries (no LLM call), "
            "or continue with the steps to write a new one.", icon=":material/memory:")
    for i, offer in enumerate(offers):
        left, right = st.columns([5, 1.4], vertical_alignment="center")
        source = "seed example" if offer["source"] == "seed" else "saved by you"
        left.markdown(f"**{offer['question']}**  \n:gray[similarity {offer['similarity']:.2f} · {source}]")
        if right.button("Use this query", key=_key(entry, f"reuse-{i}"), icon=":material/replay:"):
            _use_saved(entry, offer["question"], offer["plan"], offer["source"], "reused", offer["similarity"])
            st.rerun()
    if st.button("Continue with the steps", key=_key(entry, "to-steps"), type="primary",
                 icon=":material/arrow_forward:"):
        _do_intent(entry, ctx)
        st.rerun()


def _render_hybrid(entry, db, ctx, active):
    memory = entry["memory"] or {}
    if memory.get("unavailable"):
        st.caption(f"Memory is unavailable ({memory['unavailable']}), so the steps run without it.")
    if entry["stage"] == "similar":
        _render_similar(entry, ctx, active)
        return
    route = (entry["query"] or {}).get("route")
    if route and entry["stage"] == "query":
        _render_query(entry, db, ctx, boxed=False)
        if active and st.button("Run the steps instead", key=_key(entry, "steps-instead"), type="tertiary",
                                icon=":material/alt_route:",
                                help="Ignore the saved query and build a new one with the four steps."):
            _run_steps_instead(entry, ctx)
            st.rerun()
        return
    _render_steps(entry, db, ctx, active)


def _render_steps(entry, db, ctx, active):
    stage = STAGE_ORDER[entry["stage"]]
    trail = st.container() if active else st.expander("How this query was built")
    with trail:
        if entry["intent"]:
            _render_intent_step(entry, ctx, active)
        if entry["collections"] is not None and (stage >= 2 or entry["chosen_collections"]):
            _render_collections_step(entry, ctx, active)
        if entry["selection"] and (stage >= 3 or entry["final_selection"]):
            _render_fields_step(entry, ctx, active)
    if entry["query"] and entry["stage"] == "query":
        _render_query(entry, db, ctx, boxed=True)


# ---------- page ----------

def _start(entry, ctx):
    if entry["mode"] == "hybrid":
        _do_memory(entry, ctx)
    else:
        _do_query(entry, ctx)


def _ask_again(question, mode):
    st.session_state.pending_question = question
    st.session_state.pending_mode = mode


def _render_entry(entry, db, ctx, active):
    with st.chat_message("user"):
        st.markdown(entry["question"])
    with st.chat_message("assistant"):
        st.caption(MODES[entry["mode"]])
        if entry["mode"] == "hybrid":
            _render_hybrid(entry, db, ctx, active)
        elif entry["stage"] == "clarify_query" and active:
            for c in entry["clarifications"]:
                st.markdown(f"_{c['question']}_ → **{c['answer']}**")

            def decide():
                entry["must_decide"] = True
                _do_query(entry, ctx)

            _render_clarify(entry, ctx, entry["query"]["clarifying_question"], entry["query"]["options"],
                            on_answer=lambda: _do_query(entry, ctx), on_decide=decide)
        elif entry["query"] and entry["stage"] == "query":
            for c in entry["clarifications"]:
                st.markdown(f"_{c['question']}_ → **{c['answer']}**")
            _render_query(entry, db, ctx, boxed=False)

        if entry["stage"] == "stopped":
            st.warning(entry["stop_reason"])
        if entry["error"]:
            st.error(entry["error"])
            if entry["raw"]:
                with st.expander("Model reply"):
                    st.code(entry["raw"], language="json")
            if entry["stage"] == "start" and st.button("Retry", key=_key(entry, "retry"), icon=":material/refresh:"):
                _start(entry, ctx)
                st.rerun()

        _render_usage(entry)
        other = next(m for m in MODES if m != entry["mode"])
        st.button(f"Ask with {MODES[other]}", key=_key(entry, f"again-{other}"), type="tertiary",
                  on_click=_ask_again, args=(entry["question"], other),
                  help="Ask the same question in the other mode to compare tokens and answers.")


def _pick_example():
    st.session_state.pending_question = st.session_state.example_choice
    st.session_state.example_choice = None  # so the same example can be picked again


def render_chat(db, llm, get_hybrid):
    """llm: the chat model for every step. get_hybrid: returns HybridResources (loads them on first use)."""
    st.session_state.setdefault("history", [])
    ctx = {"llm": llm, "hybrid": get_hybrid}

    database = load_database_metadata()["database"]
    typed = st.chat_input(f"Ask a question about the {database} database…")
    mode = st.segmented_control("Mode", list(MODES), format_func=MODES.get, key="mode", default="hybrid",
                                label_visibility="collapsed") or "hybrid"
    st.caption(MODE_HELP[mode])
    st.pills("Try an example", EXAMPLES, key="example_choice", on_change=_pick_example, label_visibility="collapsed")

    question = typed or st.session_state.pop("pending_question", None)
    if question:
        entry = _new_entry(question, st.session_state.pop("pending_mode", None) or mode)
        st.session_state.history.insert(0, entry)
        _start(entry, ctx)

    history = st.session_state.history
    if not history:
        st.caption("Ask in plain English. You get the MongoDB query first, then run it when you're ready.")
        return

    if st.button("Clear chat", type="tertiary"):
        st.session_state.history = []
        st.rerun()

    for i, entry in enumerate(history):
        _render_entry(entry, db, ctx, active=(i == 0))
