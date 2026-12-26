"""Workspace-local FTS5 storage and progressive reconciliation."""

import hashlib
import os
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

from .sources import MAX, chunks, discover


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stamp(p):
    s = p.stat()
    return f"{s.st_mtime_ns}:{s.st_size}:{s.st_ino}"


class Index:
    def __init__(self, root, home=None):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("Expected a workspace directory")
        self.home = Path(
            home or os.getenv("RAG_ENGINE_HOME") or Path.home() / ".rag-engine"
        ) / digest(str(self.root).encode())
        self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.path = self.home / "search.sqlite"
        self.state = {"phase": "starting", "pending": None}
        self.stop = threading.Event()
        with closing(self.connect()) as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS shares(path TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, stamp TEXT, hash TEXT, status TEXT);
            CREATE VIRTUAL TABLE IF NOT EXISTS docs USING fts5(path,section UNINDEXED,line UNINDEXED,body,ref UNINDEXED,hash UNINDEXED);
            CREATE TABLE IF NOT EXISTS vectors(ref TEXT PRIMARY KEY, model TEXT, vec BLOB);
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        return db

    def roots(self, db):
        return [self.root] + [
            Path(x[0]) for x in db.execute("SELECT path FROM shares ORDER BY path")
        ]

    def share(self, folder, detach=False):
        p = Path(folder).resolve()
        if p == self.root or p in self.root.parents or self.root in p.parents:
            raise ValueError("Select a separate directory")
        with closing(self.connect()) as db, db:
            if detach:
                db.execute("DELETE FROM shares WHERE path=?", (str(p),))
                for row in db.execute("SELECT path FROM files").fetchall():
                    if Path(row[0]).is_relative_to(p):
                        self.remove(db, row[0])
            else:
                if not p.is_dir():
                    raise ValueError("Folder not found")
                db.execute("INSERT OR IGNORE INTO shares VALUES (?)", (str(p),))

    def remove(self, db, path):
        db.execute(
            "DELETE FROM vectors WHERE ref IN (SELECT ref FROM docs WHERE path=?)",
            (path,),
        )
        db.execute("DELETE FROM docs WHERE path=?", (path,))
        db.execute("DELETE FROM files WHERE path=?", (path,))

    def sync(self, full=False):
        self.state = {"phase": "scanning", "pending": None}
        with closing(self.connect()) as db:
            roots = self.roots(db)
            old = {r["path"]: r for r in db.execute("SELECT * FROM files")}
            current = {}
            for root in roots:
                for p in discover(root):
                    if self.home not in p.parents:
                        current[str(p)] = (p, stamp(p))
            todo = []
            with db:
                for name in old.keys() - current.keys():
                    self.remove(db, name)
                for name, (p, key) in current.items():
                    if name in old and key == old[name]["stamp"] and not full:
                        continue
                    todo.append((p, key))
                    if name in old and key != old[name]["stamp"]:
                        self.remove(db, name)
            for i, (p, key) in enumerate(todo):
                if self.stop.is_set():
                    return
                self.state = {"phase": "indexing", "pending": len(todo) - i}
                name = str(p)
                try:
                    raw = p.read_bytes()
                    h = digest(raw)
                    if len(raw) > MAX:
                        raise ValueError()
                    if (
                        name in old
                        and old[name]["hash"] == h
                        and old[name]["stamp"] == key
                    ):
                        continue
                    rows = [
                        (name, s, n, text, digest(f"{name}:{h}:{s}:{n}".encode()), h)
                        for s, n, text in chunks(p, raw)
                    ]
                    if stamp(p) != key:
                        continue
                except Exception:
                    rows = []
                    h = ""
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    if not any(p.is_relative_to(root) for root in self.roots(db)):
                        continue
                    self.remove(db, name)
                    db.executemany("INSERT INTO docs VALUES (?,?,?,?,?,?)", rows)
                    db.execute(
                        "INSERT INTO files VALUES (?,?,?,?)",
                        (name, key, h, "ready" if rows else "skipped"),
                    )
            self.state = {"phase": "ready", "pending": 0}
        return self.status()

    def status(self):
        with closing(self.connect()) as db:
            counts = dict(
                db.execute("SELECT status,count(*) FROM files GROUP BY status")
            )
            return {
                **self.state,
                "indexed": counts.get("ready", 0),
                "skipped": counts.get("skipped", 0),
                "shared": len(self.roots(db)) - 1,
            }

    def watch(self, interval=3, semantic=None):
        def run():
            last = 0
            while not self.stop.is_set():
                try:
                    full = time.monotonic() - last > 300 or not last
                    self.sync(full)
                    if full:
                        last = time.monotonic()
                    if semantic:
                        semantic.update(self)
                except Exception:
                    self.state = {"phase": "retrying", "pending": None}
                self.stop.wait(interval)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t
