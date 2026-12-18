"""
Storage for uploaded documents, rendered pages, OCR output and run records.

Callers only use the small Storage interface. Two stores implement it:
LocalStorage (a folder, the default, used by the tests and the CLI) and
SupabaseStorage in supabase_store.py (a private Supabase Storage bucket, chosen
with STORAGE_BACKEND=supabase, the deployed setting since 18 Dec 2026).

Saves are write-once by default. That is how the original OCR output is kept
safe: once a key is written, a second save to it fails unless the caller asks
for overwrite (only the run status snapshot does).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

from llm_text_runtime import env_value

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_STORAGE_DIR = "storage"
STORAGE_BACKENDS = ("local", "supabase")

# Shown to the reader when the store cannot be reached (Malay first, as on the rest of the page).
STORAGE_UNAVAILABLE_MESSAGE = (
    "Storan dalam talian tidak dapat dihubungi sekarang. Cuba lagi dalam beberapa minit. "
    "(The online storage cannot be reached right now. Try again in a few minutes.)"
)


class StorageUnavailableError(OSError):
    """The store could not be reached or refused the request after its retries."""


def storage_backend() -> str:
    """STORAGE_BACKEND from .env: "local" (default) or "supabase". Anything else is a setup error."""
    backend = (env_value("STORAGE_BACKEND", "local") or "local").strip().lower()
    if backend not in STORAGE_BACKENDS:
        raise ValueError(f"STORAGE_BACKEND must be one of {', '.join(STORAGE_BACKENDS)}, not {backend!r}.")
    return backend


class Storage(Protocol):
    def save(self, key: str, data: bytes, *, overwrite: bool = False) -> None: ...

    def load(self, key: str) -> bytes: ...

    def exists(self, key: str) -> bool: ...

    def list(self, prefix: str) -> list[str]: ...


class LocalStorage:
    """Files under one root folder. Keys are relative paths with forward slashes."""

    def __init__(self, root: str | Path | None = None):
        root = Path(root or env_value("STORAGE_DIR", DEFAULT_STORAGE_DIR))
        self.root = (root if root.is_absolute() else PROJECT_DIR / root).resolve()

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root not in path.parents:
            raise ValueError(f"Storage key is outside the storage folder: {key!r}")
        return path

    def save(self, key: str, data: bytes, *, overwrite: bool = False) -> None:
        path = self._path(key)
        if path.exists() and not overwrite:
            raise FileExistsError(f"Storage key already exists and is write-once: {key}")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file first so a reader never sees a half-written file.
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, path)

    def load(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def list(self, prefix: str) -> list[str]:
        """Keys of the stored files under a folder prefix such as "runs/", sorted."""
        folder = self._path(prefix.rstrip("/") + "/x").parent
        if not folder.is_dir():
            return []
        return sorted(
            path.relative_to(self.root).as_posix()
            for path in folder.rglob("*")
            if path.is_file() and not path.name.endswith(".tmp")
        )
