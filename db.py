# =============================================================
#  Audio_Transkription_Notes_Pipeline - db.py
#  Lightweight SQLite transcript log.
#  Tracks every processed file: model, language, duration,
#  segment count, and notes generation status.
#  Enables cross-session queries: "what files have I processed?"
#
#  Usage:
#    from db import TranscriptDB
#    tdb = TranscriptDB()
#    tdb.log(file, model, language, segment_count, duration, notes_generated)
#    tdb.list_all()
# =============================================================

import sqlite3
import logging
from pathlib import Path
from datetime import datetime

log = logging.getLogger(__name__)

_HERE = Path(__file__).parent.resolve()
_DB_PATH = _HERE / "transcripts.db"

_CREATE = """
CREATE TABLE IF NOT EXISTS transcripts (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path        TEXT    NOT NULL,
    file_name        TEXT    NOT NULL,
    whisper_model    TEXT,
    language         TEXT,
    segment_count    INTEGER,
    duration_sec     REAL,
    notes_generated  INTEGER DEFAULT 0,
    notes_backend    TEXT,
    processed_at     TEXT    DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_file ON transcripts(file_path);
"""


class TranscriptDB:
    """Simple SQLite log for processed audio/video files."""

    def __init__(self, db_path: Path = _DB_PATH):
        self.db_path = db_path
        self._init()

    def _init(self):
        conn = sqlite3.connect(self.db_path)
        conn.executescript(_CREATE)
        conn.commit()
        conn.close()

    def log(self, file_path: str, whisper_model: str, language: str,
            segment_count: int, duration_sec: float,
            notes_generated: bool = False, notes_backend: str = "") -> None:
        """Insert or update a transcript log entry."""
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """INSERT INTO transcripts
               (file_path, file_name, whisper_model, language,
                segment_count, duration_sec, notes_generated, notes_backend)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (file_path, Path(file_path).name, whisper_model, language,
             segment_count, round(duration_sec, 1),
             int(notes_generated), notes_backend),
        )
        conn.commit()
        conn.close()
        log.info("DB: logged %s (%d segments, %.0fs).",
                 Path(file_path).name, segment_count, duration_sec)

    def list_all(self) -> list[dict]:
        """Return all log entries as a list of dicts."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM transcripts ORDER BY processed_at DESC"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def print_summary(self) -> None:
        """Print a compact table of all processed files."""
        rows = self.list_all()
        if not rows:
            print("  No files logged yet.")
            return
        print(f"\n  {'File':<40} {'Model':<12} {'Lang':<6} {'Segs':>5} {'Min':>6} {'Notes'}")
        print(f"  {'-'*80}")
        for r in rows:
            mins = f"{r['duration_sec']/60:.1f}" if r['duration_sec'] else "-"
            notes = r['notes_backend'] if r['notes_generated'] else "-"
            print(f"  {r['file_name'][:39]:<40} {(r['whisper_model'] or '-')[:11]:<12} "
                  f"{(r['language'] or '-')[:5]:<6} {r['segment_count'] or 0:>5} "
                  f"{mins:>6} {notes}")


if __name__ == "__main__":
    db = TranscriptDB()
    db.print_summary()
