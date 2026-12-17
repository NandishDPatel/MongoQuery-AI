"""MongoDB connection helpers. No Streamlit here, so scripts and tests can use it too."""

import certifi
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database


def _needs_tls(uri: str) -> bool:
    uri = uri.lower()
    return uri.startswith("mongodb+srv://") or "tls=true" in uri or "ssl=true" in uri


def create_client(uri: str, timeout_ms: int = 5000) -> MongoClient:
    """Create a client and check the server is reachable (raises if not)."""
    options = {"serverSelectionTimeoutMS": timeout_ms}
    if _needs_tls(uri):
        # Atlas and other TLS hosts: use certifi's CA bundle so macOS/Docker certs don't matter.
        options["tlsCAFile"] = certifi.where()
    client = MongoClient(uri, **options)
    client.server_info()
    return client


def get_database(uri: str, db_name: str) -> Database:
    return create_client(uri)[db_name]


def get_collection(uri: str, db_name: str, collection_name: str) -> Collection:
    return create_client(uri)[db_name][collection_name]
