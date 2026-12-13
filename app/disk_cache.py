"""Local, content-addressed render store. All public calls run off the event loop."""
import base64
from contextlib import closing, contextmanager, suppress
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import sqlite3
from uuid import uuid4
import threading
import time


class DiskCache:
    def __init__(self, root):
        self.root = Path(os.getenv("LIVE_DISK_CACHE_DIR") or root / "cache/everyweeb-v3")
        self.limit = int(os.getenv("LIVE_DISK_CACHE_BYTES", 1024 << 20))
        self.enabled = os.getenv("LIVE_DISK_CACHE_ENABLED", "1") != "0" and self.limit > 0
        self.lock = threading.Lock()
        self.initialized = False

    @contextmanager
    def database(self):
        with self.lock:
            directory = self.root / "rendered"
            directory.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.root / "index.sqlite")) as db, db:
                db.row_factory = sqlite3.Row
                if not self.initialized:
                    db.executescript("""
                        PRAGMA journal_mode=WAL;
                        CREATE TABLE IF NOT EXISTS pages(
                            body_sha TEXT, settings TEXT, page_id TEXT, canonical_pixel_hash TEXT,
                            language TEXT, mode TEXT, model TEXT, sfx_mode TEXT, target_lang TEXT,
                            glossary_revision TEXT, pipeline_revision TEXT, render_path TEXT,
                            render_bytes INTEGER, sha256 TEXT, last_access INTEGER, status TEXT,
                            metadata TEXT, PRIMARY KEY(body_sha,settings));
                        CREATE TABLE IF NOT EXISTS aliases(
                            body_sha TEXT PRIMARY KEY, canonical_pixel_hash TEXT);
                        CREATE INDEX IF NOT EXISTS pixels ON pages(canonical_pixel_hash,settings);
                        CREATE INDEX IF NOT EXISTS page ON pages(page_id);
                        CREATE INDEX IF NOT EXISTS lru ON pages(last_access);
                        CREATE INDEX IF NOT EXISTS renders ON pages(render_path);
                    """)
                    self.trim(db)
                    self.initialized = True
                yield db

    def remove(self, db, row):
        db.execute("DELETE FROM pages WHERE rowid=?", (row["rowid"],))
        db.execute("""DELETE FROM aliases WHERE canonical_pixel_hash=?
                      AND NOT EXISTS (SELECT 1 FROM pages WHERE canonical_pixel_hash=?)""",
                   (row["canonical_pixel_hash"], row["canonical_pixel_hash"]))
        path = row["render_path"]
        if path and not db.execute("SELECT 1 FROM pages WHERE render_path=?", (path,)).fetchone():
            with suppress(OSError):
                (self.root / "rendered" / Path(path).name).unlink(missing_ok=True)

    def trim(self, db):
        total = db.execute("SELECT coalesce(sum(render_bytes + length(cast(metadata AS blob))),0) FROM pages").fetchone()[0]
        while total > self.limit:
            row = db.execute("SELECT rowid,* FROM pages ORDER BY last_access LIMIT 1").fetchone()
            total -= row["render_bytes"] + len(row["metadata"].encode())
            self.remove(db, row)

    def put(self, key, pixels, page_id, result, geometry=""):
        body, _, glossary, language, mode, model, sfx, target = key[:8]
        pipeline = key[-1]
        page_id = sha256(page_id.encode()).hexdigest() if page_id else ""
        metadata = dict(result, _geometry=geometry)
        encoded = metadata.pop("image_base64", None)
        raw = base64.b64decode(encoded, validate=True) if encoded else b""
        digest = sha256(raw).hexdigest()
        path = f"rendered/{digest}.webp" if raw else ""
        settings = sha256(json.dumps(key[1:]).encode()).hexdigest()
        with self.database() as db:
            if path:
                dest = self.root / path
                name = dest.with_suffix(f".{uuid4().hex}.tmp")
                try:
                    with name.open("xb") as tmp:
                        tmp.write(raw)
                    os.replace(name, dest)
                finally:
                    name.unlink(missing_ok=True)
            old = db.execute("SELECT rowid,* FROM pages WHERE body_sha=? AND settings=?", (body, settings)).fetchone()
            db.execute("INSERT OR REPLACE INTO pages VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (body, settings, page_id, pixels, language, mode, model, sfx, target, glossary,
                        pipeline, path, len(raw), digest, time.time_ns(), "ready", json.dumps(metadata, ensure_ascii=False)))
            if old and old["render_path"] != path:
                self.remove(db, old)
            self.trim(db)

    def lookup(self, requests, check=False):
        with self.database() as db:
            return [self.read(db, *query, check=check) for query in requests]

    def read(self, db, key, pixels, page_id, geometry="", check=False):
        page_id = sha256(page_id.encode()).hexdigest() if page_id else ""
        column = "canonical_pixel_hash" if pixels else "body_sha"
        settings = sha256(json.dumps(key[1:]).encode()).hexdigest()
        row = db.execute(f"""SELECT rowid,* FROM pages WHERE {column}=? AND settings=? AND status='ready'
                             ORDER BY (page_id=?) DESC, last_access DESC LIMIT 1""",
                         (pixels or key[0], settings, page_id)).fetchone()
        if not row and not pixels:
            row = db.execute("""SELECT rowid,* FROM pages WHERE canonical_pixel_hash=(
                SELECT canonical_pixel_hash FROM aliases WHERE body_sha=?) AND settings=? AND status='ready'""",
                             (key[0], settings)).fetchone()
        if not row:
            if check or pixels:
                return None, "never_prefetched"
            other = db.execute("SELECT * FROM pages WHERE body_sha=? ORDER BY last_access DESC LIMIT 1",
                               (key[0],)).fetchone()
            if not other and page_id:
                other = db.execute("SELECT * FROM pages WHERE page_id=? ORDER BY last_access DESC LIMIT 1",
                                   (page_id,)).fetchone()
            if other:
                if other["pipeline_revision"] != key[-1]:
                    return None, "pipeline_revision"
                if other["glossary_revision"] != key[2]:
                    return None, "glossary_revision"
                if geometry and page_id and other["page_id"] == page_id:
                    shape = json.loads(other["metadata"]).get("_geometry")
                    if shape and shape != geometry:
                        return None, "different_capture_geometry"
                return None, "different_settings" if other["settings"] != settings else "different_image_bytes"
            return None, "never_prefetched"
        try:
            raw = b""
            if row["render_path"]:
                path = self.root / "rendered" / Path(row["render_path"]).name
                raw = path.read_bytes()
                if len(raw) != row["render_bytes"] or sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError("Invalid cached render")
            result = json.loads(row["metadata"])
            result.pop("_geometry", None)
            if not check:
                result["image_base64"] = base64.b64encode(raw).decode("ascii") if raw else None
        except (OSError, ValueError, TypeError):
            self.remove(db, row)
            return None, "disk_missing"
        if not check:
            if pixels and key[0] != row["body_sha"]:
                db.execute("INSERT OR REPLACE INTO aliases VALUES(?,?)", (key[0], pixels))
            db.execute("UPDATE pages SET last_access=? WHERE rowid=?", (time.time_ns(), row["rowid"]))
        return (True if check else (result, row["canonical_pixel_hash"])), "none"

    def clear(self):
        with self.database() as db:
            db.execute("DELETE FROM pages")
            db.execute("DELETE FROM aliases")
            for path in (self.root / "rendered").glob("*.webp"):
                if len(path.stem) == 64:
                    path.unlink(missing_ok=True)

    def safe(self, operation, *args):
        try:
            return operation(*args)
        except (OSError, sqlite3.Error, ValueError, TypeError):
            logging.warning("Live disk cache unavailable during %s", operation.__name__)
            return None
