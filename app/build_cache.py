"""Shared helpers for the ingestion and index build commands."""
from contextlib import closing, contextmanager
import hashlib
import sqlite3


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def build_lock(directory):
    """Serialize writers to one build directory, including separate CLI processes."""
    directory.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(directory / ".build-lock.sqlite3", timeout=300)) as lock:
        lock.execute("BEGIN IMMEDIATE")
        yield
