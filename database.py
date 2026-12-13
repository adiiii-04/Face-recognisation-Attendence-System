"""SQLite database initialization and data access helpers for FACEATTEND AI."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from typing import Any, Generator

from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATABASE_DIR = os.path.join(BASE_DIR, "database")
DB_PATH = os.path.join(DATABASE_DIR, "face_attendance.db")


def get_writable_base_dir() -> str:
    """Return a writable directory for runtime data (uses /tmp on read-only serverless hosts)."""
    if os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV") or not os.access(BASE_DIR, os.W_OK):
        return os.path.join(tempfile.gettempdir(), "face_attendance")
    return BASE_DIR


def get_db_path() -> str:
    """Return the active SQLite database file path (respecting env override for testing)."""
    override = os.environ.get("FACEATTEND_DB_PATH")
    if override:
        return override
    runtime_base = get_writable_base_dir()
    if runtime_base != BASE_DIR:
        return os.path.join(runtime_base, "database", "face_attendance.db")
    return DB_PATH


@contextmanager
def get_connection() -> Generator[sqlite3.Connection, None, None]:
    """Yield a SQLite connection with Row factory and foreign keys enabled."""
    db_path = get_db_path()
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create database tables, indexes, default settings, and initial admin account."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS admin (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                enrollment_number TEXT UNIQUE NOT NULL,
                branch TEXT NOT NULL,
                semester TEXT NOT NULL,
                section TEXT NOT NULL,
                email TEXT DEFAULT '',
                consent_given INTEGER NOT NULL DEFAULT 0,
                consent_timestamp TEXT DEFAULT '',
                is_demo INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Present',
                session_id TEXT NOT NULL DEFAULT 'Morning',
                confidence REAL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                UNIQUE (student_id, date, session_id)
            );

            CREATE TABLE IF NOT EXISTS face_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER UNIQUE NOT NULL,
                biometric_model_data TEXT NOT NULL,
                dataset_dir TEXT NOT NULL,
                sample_count INTEGER NOT NULL DEFAULT 0,
                model_label INTEGER UNIQUE NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_attendance_date ON attendance(date);
            CREATE INDEX IF NOT EXISTS idx_attendance_student ON attendance(student_id);
            CREATE INDEX IF NOT EXISTS idx_students_enrollment ON students(enrollment_number);
            """
        )

        # Seed default admin only when no admin account exists.
        existing_admin = conn.execute("SELECT id FROM admin LIMIT 1").fetchone()
        if existing_admin is None:
            default_user = os.environ.get("FACEATTEND_ADMIN_USER", "admin")
            default_pass = os.environ.get("FACEATTEND_ADMIN_PASS", "Admin@123")
            conn.execute(
                "INSERT INTO admin (username, password_hash) VALUES (?, ?)",
                (default_user, generate_password_hash(default_pass)),
            )

        # Seed configurable recognition settings if absent.
        default_settings = {
            "confidence_threshold": "65.0",
            "cooldown_seconds": "10",
            "default_session": "Morning",
        }
        for key, value in default_settings.items():
            conn.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                (key, value),
            )


def verify_admin_credentials(username: str, password: str) -> sqlite3.Row | None:
    """Validate admin username and password against stored hash."""
    with get_connection() as conn:
        admin = conn.execute(
            "SELECT id, username, password_hash FROM admin WHERE username = ?",
            (username.strip(),),
        ).fetchone()
        if admin and check_password_hash(admin["password_hash"], password):
            return admin
    return None


def update_admin_password(admin_id: int, current_password: str, new_password: str) -> tuple[bool, str]:
    """Update an admin's password after verifying their current password."""
    if len(new_password) < 8:
        return False, "New password must be at least 8 characters long."
    with get_connection() as conn:
        admin = conn.execute(
            "SELECT id, password_hash FROM admin WHERE id = ?",
            (admin_id,),
        ).fetchone()
        if not admin:
            return False, "Admin account not found."
        if not check_password_hash(admin["password_hash"], current_password):
            return False, "Current password is incorrect."
        conn.execute(
            "UPDATE admin SET password_hash = ? WHERE id = ?",
            (generate_password_hash(new_password), admin_id),
        )
    return True, "Password updated successfully."


def get_settings() -> dict[str, str]:
    """Return all application settings as a key-value dict."""
    with get_connection() as conn:
        rows = conn.execute("SELECT key, value FROM settings").fetchall()
        return {row["key"]: row["value"] for row in rows}


def update_setting(key: str, value: str) -> None:
    """Persist a single application setting."""
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(value)),
        )


def get_student_by_id(student_id: int) -> dict[str, Any] | None:
    """Fetch a single student along with face registration metadata."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT s.*, fd.sample_count, fd.updated_at AS face_updated_at
            FROM students s
            LEFT JOIN face_data fd ON fd.student_id = s.id
            WHERE s.id = ?
            """,
            (student_id,),
        ).fetchone()
        return dict(row) if row else None


def get_all_students(search: str = "", branch: str = "", semester: str = "") -> list[dict[str, Any]]:
    """Return registered students matching optional search and filter criteria."""
    query = """
        SELECT s.*, COALESCE(fd.sample_count, 0) AS sample_count,
               fd.updated_at AS face_updated_at
        FROM students s
        LEFT JOIN face_data fd ON fd.student_id = s.id
        WHERE 1=1
    """
    params: list[Any] = []
    if search:
        like = f"%{search.strip()}%"
        query += " AND (s.name LIKE ? OR s.enrollment_number LIKE ? OR s.email LIKE ?)"
        params.extend([like, like, like])
    if branch:
        query += " AND s.branch = ?"
        params.append(branch)
    if semester:
        query += " AND s.semester = ?"
        params.append(semester)
    query += " ORDER BY s.created_at DESC, s.id DESC"

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def seed_demo_data() -> dict[str, int]:
    """Insert synthetic demo students and attendance records for non-biometric demos."""
    demo_students = [
        ("Aarav Sharma", "DEMO2026001", "CSE", "6", "A", "aarav.demo@example.edu"),
        ("Priya Nair", "DEMO2026002", "CSE", "6", "A", "priya.demo@example.edu"),
        ("Rohan Verma", "DEMO2026003", "AI & ML", "4", "B", "rohan.demo@example.edu"),
        ("Sneha Kulkarni", "DEMO2026004", "IT", "6", "A", "sneha.demo@example.edu"),
        ("Kabir Mehta", "DEMO2026005", "ECE", "4", "B", "kabir.demo@example.edu"),
        ("Ananya Das", "DEMO2026006", "CSE", "2", "C", "ananya.demo@example.edu"),
    ]

    inserted_students = 0
    inserted_attendance = 0
    today = date.today()

    with get_connection() as conn:
        student_ids: list[int] = []
        for name, enroll, branch, sem, sec, email in demo_students:
            existing = conn.execute(
                "SELECT id FROM students WHERE enrollment_number = ?", (enroll,)
            ).fetchone()
            if existing:
                student_ids.append(existing["id"])
                continue
            cur = conn.execute(
                """
                INSERT INTO students
                    (name, enrollment_number, branch, semester, section, email,
                     consent_given, consent_timestamp, is_demo)
                VALUES (?, ?, ?, ?, ?, ?, 0, 'Demo Record (No Biometrics)', 1)
                """,
                (name, enroll, branch, sem, sec, email),
            )
            student_ids.append(int(cur.lastrowid))
            inserted_students += 1

        # Create realistic attendance patterns for the past 7 days including today.
        attendance_patterns = [
            [0, 1, 2, 3, 4],       # today: 5 of 6 present
            [0, 1, 2, 4, 5],       # -1 day
            [0, 2, 3, 4],          # -2 days
            [1, 2, 3, 4, 5],       # -3 days
            [0, 1, 3, 5],          # -4 days
            [0, 1, 2, 3, 4, 5],    # -5 days
            [0, 1, 2, 4],          # -6 days
        ]
        for day_offset, present_indices in enumerate(attendance_patterns):
            rec_date = (today - timedelta(days=day_offset)).isoformat()
            for idx in present_indices:
                sid = student_ids[idx]
                rec_time = datetime.now().replace(
                    hour=9, minute=5 + idx * 4, second=12 + idx * 3
                ).strftime("%H:%M:%S")
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO attendance
                        (student_id, date, time, status, session_id, confidence)
                    VALUES (?, ?, ?, 'Present', 'Morning', NULL)
                    """,
                    (sid, rec_date, rec_time),
                )
                inserted_attendance += cur.rowcount

    return {
        "students_added": inserted_students,
        "attendance_added": inserted_attendance,
    }


def clear_demo_data() -> int:
    """Remove only synthetic demo students (and cascade their demo attendance)."""
    with get_connection() as conn:
        cur = conn.execute("DELETE FROM students WHERE is_demo = 1")
        return cur.rowcount


def has_demo_data() -> bool:
    """Check whether any demo records currently exist in the database."""
    with get_connection() as conn:
        row = conn.execute("SELECT 1 FROM students WHERE is_demo = 1 LIMIT 1").fetchone()
        return row is not None
