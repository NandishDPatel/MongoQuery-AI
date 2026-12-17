"""The Streamlit page: connects to the configured database, then shows three tabs:
Chat (ask questions in plain English), Token usage (what each mode cost) and Explore data (collections and schemas).
"""

from html import escape

import pandas as pd
import streamlit as st

from mongoquery.config import get_settings
from mongoquery.db import collection_counts, get_database
from mongoquery.llm import build_llm
from mongoquery.metadata import load_collection_metadata, load_database_metadata
from mongoquery.retrieval import CollectionShortlist, ExampleStore, FastEmbedder
from mongoquery.services.hybrid import HybridResources
from mongoquery.ui.chat import render_chat
from mongoquery.ui.styles import apply_custom_css
from mongoquery.ui.usage import render_usage_sidebar, render_usage_tab


@st.cache_resource(ttl="2h", show_spinner=False)
def _connect(uri, db_name):
    return get_database(uri, db_name)


@st.cache_resource(show_spinner=False)
def _llm(settings):
    return build_llm(settings)


@st.cache_resource(show_spinner="Loading the embedding model (first time downloads about 70 MB)…")
def _hybrid_resources():
    """Embed the verified examples and the schema descriptions once per server process."""
    embedder = FastEmbedder()
    return HybridResources(store=ExampleStore(embedder), shortlist=CollectionShortlist(embedder))


@st.cache_data(ttl=60, show_spinner=False)
def _counts(_db, db_name):
    # _db is not hashed by Streamlit (leading underscore); db_name keys the cache.
    return collection_counts(_db)


def _fields_table(fields, prefix=""):
    """Flatten nested field metadata into rows for a table."""
    rows = []
    for f in fields:
        path = f"{prefix}{f['name']}"
        type_ = f["type"]
        if type_ == "array":
            type_ = f"array<{f['items']['type']}>"
        notes = []
        if f.get("optional"):
            notes.append("optional")
        if f.get("nullable"):
            notes.append("nullable")
        if "allowed_values" in f:
            notes.append("values: " + ", ".join(map(str, f["allowed_values"])))
        rows.append({"Field": path, "Type": type_, "Description": f["description"], "Notes": "; ".join(notes)})
        children = f.get("fields") or f.get("items", {}).get("fields")
        if children:
            rows += _fields_table(children, prefix=f"{path}.")
    return rows


def _render_sidebar(db_name, counts, error):
    st.sidebar.markdown("## MongoDB")
    if error:
        st.sidebar.error(f"Not connected\n\n{error}")
        return
    st.sidebar.markdown(
        f'<div class="status-ok"><span class="dot"></span>Connected to <b>{escape(db_name)}</b></div>',
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("**Collections**")
    st.sidebar.markdown(
        "\n".join(f"- {name} · {count:,} docs" for name, count in counts.items())
        or "_This database has no collections._"
    )
    if st.sidebar.button("Refresh", width="stretch"):
        _counts.clear()
        st.rerun()
    render_usage_sidebar()


def _render_collection_card(name, count):
    meta = load_collection_metadata(name)
    if meta is None:
        st.markdown(
            f"""<div class="collection-card unknown">
                <h3>{escape(name)}</h3>
                <p>No metadata for this collection in data/metadata/.</p>
                <div class="stats"><span>{count:,} documents</span></div>
            </div>""",
            unsafe_allow_html=True,
        )
        return

    links = sorted({r["references"].split(".")[0] for r in meta["relationships"]} - {name})
    stats = [f"{count:,} documents", f"{len(meta['fields'])} fields"]
    if links:
        stats.append("links to " + ", ".join(links))
    st.markdown(
        f"""<div class="collection-card">
            <h3>{escape(name)}</h3>
            <p>{escape(meta['description'])}</p>
            <div class="stats">{''.join(f'<span>{escape(s)}</span>' for s in stats)}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def _render_overview(counts):
    overview = load_database_metadata()
    st.markdown(overview["description"])

    described = [c["name"] for c in overview["collections"]]
    missing = [name for name in described if name not in counts]
    if missing:
        st.warning(
            f"Described in data/metadata but not in the database: {', '.join(missing)}. "
            "Run `python scripts/import_olist.py` to load them."
        )

    col1, col2, col3 = st.columns(3)
    col1.metric("Collections", len(counts))
    col2.metric("Documents", f"{sum(counts.values()):,}")
    col3.metric("Described in metadata", f"{sum(n in counts for n in described)} / {len(described)}")

    st.subheader("Collections")
    # Described collections first, in the order the metadata lists them; anything else after.
    ordered = [n for n in described if n in counts] + [n for n in counts if n not in described]
    left, right = st.columns(2, gap="medium")
    for i, name in enumerate(ordered):
        with left if i % 2 == 0 else right:
            _render_collection_card(name, counts[name])

    _render_schema_explorer([n for n in ordered if load_collection_metadata(n)])


def _render_schema_explorer(names):
    if not names:
        return
    st.subheader("Schema explorer")
    for tab, name in zip(st.tabs(names), names):
        meta = load_collection_metadata(name)
        with tab:
            st.markdown(f"Primary key: `{meta['primary_key']}`")
            st.dataframe(
                pd.DataFrame(_fields_table(meta["fields"])),
                hide_index=True,
                width="stretch",
                column_config={
                    "Field": st.column_config.TextColumn(width="medium"),
                    "Type": st.column_config.TextColumn(width="small"),
                    "Description": st.column_config.TextColumn(width="large"),
                    "Notes": st.column_config.TextColumn(width="large"),
                },
            )
            if meta["relationships"]:
                st.markdown("**Links**")
                st.markdown("\n".join(
                    f"- `{r['field']}` → `{r['references']}`: {r['description']}" for r in meta["relationships"]
                ))
            st.markdown("**You could ask:** " + " · ".join(f"_{q}_" for q in meta["example_questions"]))


def run():
    st.set_page_config(page_title="MongoQuery AI", page_icon="🍃", layout="wide")
    apply_custom_css()
    st.markdown(
        """<div class="app-header">
            <h1>MongoQuery AI</h1>
            <p>Ask questions about your MongoDB data in plain English.</p>
        </div>""",
        unsafe_allow_html=True,
    )

    try:
        settings = get_settings()
    except RuntimeError as e:
        st.error(str(e))
        st.stop()

    counts, error = {}, None
    try:
        with st.spinner(f"Connecting to {settings.db_name}..."):
            db = _connect(settings.mongo_uri, settings.db_name)
            counts = _counts(db, settings.db_name)
    except Exception as e:
        error = str(e)

    _render_sidebar(settings.db_name, counts, error)
    if error:
        st.error("Could not connect to MongoDB. Check MONGODB_CONNECTION_STRING in .env.")
        st.stop()

    chat_tab, usage_tab, explore_tab = st.tabs(["💬 Chat", "📊 Token usage", "🗂️ Explore data"])
    with chat_tab:
        render_chat(db, _llm(settings), _hybrid_resources)
    with usage_tab:
        render_usage_tab()
    with explore_tab:
        _render_overview(counts)
