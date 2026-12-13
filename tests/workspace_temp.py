"""Workspace-local temporary folders with inherited Windows ACLs."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import time
from uuid import uuid4


@contextmanager
def TemporaryDirectory():
    directory = Path(__file__).resolve().parents[1] / "cache" / ("test-" + uuid4().hex)
    directory.mkdir(parents=True)
    try:
        yield str(directory)
    finally:
        for attempt in range(8):
            try:
                shutil.rmtree(directory)
                break
            except FileNotFoundError:
                # SQLite may remove WAL/SHM files during directory enumeration.
                if not directory.exists():
                    break
                if attempt == 7:
                    raise
            except OSError as error:
                if attempt == 7 or getattr(error, "winerror", None) not in (32, 145):
                    raise
                time.sleep(.05 * (attempt + 1))
