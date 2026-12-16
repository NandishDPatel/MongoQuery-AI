"""Read the hand-written schema descriptions in data/metadata/ and render them for the LLM.

Field paths are dotted, e.g. "items.price" for the price of each element of the items array.
A "selection" maps collection names to the set of field paths chosen for a question; it is
how the step-by-step pipeline narrows the schema before the query is written.
"""

import json
from functools import lru_cache

from mongoquery.config import METADATA_DIR

Selection = dict[str, set[str]]


@lru_cache
def load_database_metadata() -> dict:
    """The database overview: description, conventions and the list of collections."""
    return json.loads((METADATA_DIR / "database.json").read_text())


@lru_cache
def load_collection_metadata(collection: str) -> dict | None:
    """Field-level metadata for one collection, or None if there is no metadata file for it."""
    for entry in load_database_metadata()["collections"]:
        if entry["name"] == collection:
            return json.loads((METADATA_DIR / entry["metadata_file"]).read_text())
    return None


def collection_names() -> list[str]:
    return [c["name"] for c in load_database_metadata()["collections"]]


def _children(field: dict) -> list[dict]:
    return field.get("fields") or field.get("items", {}).get("fields") or []


def _walk(fields: list[dict], prefix: str = ""):
    """Yield (path, field) for every field, parents before their children."""
    for f in fields:
        path = f"{prefix}{f['name']}"
        yield path, f
        yield from _walk(_children(f), f"{path}.")


@lru_cache
def all_paths(collection: str) -> tuple[str, ...]:
    """Every described path in a collection, parents included."""
    return tuple(path for path, _ in _walk(load_collection_metadata(collection)["fields"]))


@lru_cache
def leaf_paths(collection: str) -> tuple[str, ...]:
    """Paths that hold values (no sub-fields): the units the column picker works with."""
    return tuple(path for path, f in _walk(load_collection_metadata(collection)["fields"]) if not _children(f))


def field_description(collection: str, path: str) -> str:
    for p, f in _walk(load_collection_metadata(collection)["fields"]):
        if p == path:
            return f["description"]
    return ""


def expand_paths(collection: str, paths) -> set[str]:
    """Turn chosen paths into leaf paths: a parent such as "items" means all of its leaves.
    Unknown paths are dropped."""
    leaves = leaf_paths(collection)
    chosen = set()
    for path in paths:
        chosen |= {leaf for leaf in leaves if leaf == path or leaf.startswith(f"{path}.")}
    return chosen


def required_paths(collections) -> Selection:
    """Fields that are always kept: each collection's primary key, and the fields that link
    it to the other chosen collections (so the query can join them)."""
    chosen = set(collections)
    required = {}
    for name in chosen:
        meta = load_collection_metadata(name)
        keep = {meta["primary_key"]}
        keep |= {r["field"] for r in meta["relationships"] if r["references"].split(".")[0] in chosen - {name}}
        required[name] = expand_paths(name, keep)
    return required


def path_is_described(collection: str, path: str, selection: set[str] | None = None) -> bool:
    """True if a dotted path (array indexes such as ".0" allowed) is a described field.
    With a selection, the path must also be one of the chosen leaves, an ancestor of one, or below one."""
    parts = [p for p in path.split(".") if not p.isdigit()]
    clean = ".".join(parts)
    if clean == "_id":
        return True
    if clean not in all_paths(collection):
        return False
    if selection is None:
        return True
    return any(leaf == clean or leaf.startswith(f"{clean}.") or clean.startswith(f"{leaf}.") for leaf in selection)


# ---------- rendering for prompts ----------

def _field_line(path: str, f: dict) -> str:
    if f["type"] == "array":
        kind = "array of objects" if _children(f) else f"array of {f['items']['type']}"
    else:
        kind = f["type"]
    flags = [x for x in ("optional", "nullable") if f.get(x)]
    line = f"- {path} ({kind}{', ' + ', '.join(flags) if flags else ''}): {f['description']}"
    values = f.get("allowed_values") or f.get("items", {}).get("allowed_values")
    if values:
        line += " Values: " + ", ".join(json.dumps(v, ensure_ascii=False) for v in values)
    if "lookup" in f:
        line += " Codes: " + "; ".join(f"{k} = {v}" for k, v in f["lookup"].items())
    return line


# Long reference lists in the conventions, and the fields that need them. With a selection, a list is only
# included when a selected field could use it (saves ~500 tokens when neither categories nor states are involved).
CONVENTION_NEEDS = {"Category names": "categor", "States are": "state"}


def database_header(selection: Selection | None = None) -> str:
    overview = load_database_metadata()
    paths = " ".join(p for paths in (selection or {}).values() for p in paths).lower()
    parts = [f"Database: {overview['database']}", overview["description"], "", "Conventions:"]
    for c in overview["conventions"]:
        needs = next((word for prefix, word in CONVENTION_NEEDS.items() if c.startswith(prefix)), None)
        if selection is None or needs is None or needs in paths:
            parts.append(f"- {c}")
    return "\n".join(parts)


def collections_summary(names: list[str] | None = None) -> str:
    """One paragraph per collection (all, or only `names`): description, size, top-level fields and links."""
    parts = []
    for entry in load_database_metadata()["collections"]:
        if names is not None and entry["name"] not in names:
            continue
        meta = load_collection_metadata(entry["name"])
        top = ", ".join(f["name"] for f in meta["fields"])
        parts += [
            f"## {meta['collection']} ({meta['document_count']:,} documents)",
            meta["description"],
            f"Top-level fields: {top}",
        ]
        if meta["relationships"]:
            parts.append("Links: " + "; ".join(f"{r['field']} -> {r['references']}" for r in meta["relationships"]))
        parts.append("")
    return "\n".join(parts).strip()


def collection_schema(collection: str, selection: set[str] | None = None) -> str:
    """Field lines for one collection; with a selection, only chosen fields and their parents."""
    meta = load_collection_metadata(collection)
    lines = [f"## Collection {meta['collection']} ({meta['document_count']:,} documents)", meta["description"]]
    for path, f in _walk(meta["fields"]):
        if selection is None or any(leaf == path or leaf.startswith(f"{path}.") for leaf in selection):
            lines.append(_field_line(path, f))
    links = [r for r in meta["relationships"] if selection is None or path_is_described(collection, r["field"], selection)]
    if links:
        lines.append("Links: " + "; ".join(f"{r['field']} -> {r['references']}" for r in links))
    return "\n".join(lines)


def schema_for_llm(selection: Selection | None = None) -> str:
    """The schema text for the query writer: the whole database, or only the selected collections and fields."""
    names = collection_names() if selection is None else [n for n in collection_names() if n in selection]
    parts = [database_header(selection)]
    for name in names:
        parts += ["", collection_schema(name, None if selection is None else selection[name])]
    return "\n".join(parts)


@lru_cache
def full_schema_for_llm() -> str:
    return schema_for_llm()
