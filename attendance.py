"""Attendance recording, analytics, reporting, and CSV/Excel export module."""

from __future__ import annotations

import csv
import io
import sqlite3
import threading
import time
import zipfile
from datetime import date, datetime, timedelta
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from database import get_connection, get_student_by_id

_cooldown_lock = threading.Lock()
_last_marked_attempt: dict[tuple[int, str], float] = {}


def _sanitize_spreadsheet_cell(value: Any) -> str:
    """Neutralize formula injection in exported CSV/spreadsheet cells."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def mark_student_attendance(
    student_id: int,
    session_id: str = "Morning",
    confidence: float | None = None,
    cooldown_seconds: int = 10,
) -> dict[str, Any]:
    """Record attendance for a recognized student with cooldown and duplicate protection."""
    student = get_student_by_id(student_id)
    if not student:
        return {
            "success": False,
            "marked": False,
            "already_marked": False,
            "message": "Student record not found.",
        }

    session_clean = (session_id or "Morning").strip()[:40]
    today_str = date.today().isoformat()
    now_str = datetime.now().strftime("%H:%M:%S")
    now_ts = time.monotonic()

    with _cooldown_lock:
        key = (student_id, session_clean)
        last_ts = _last_marked_attempt.get(key)
        if last_ts is not None and (now_ts - last_ts) < max(0, cooldown_seconds):
            # Still check if already in DB so UI shows accurate status.
            with get_connection() as conn:
                existing = conn.execute(
                    """
                    SELECT id, date, time, status, session_id
                    FROM attendance
                    WHERE student_id = ? AND date = ? AND session_id = ?
                    """,
                    (student_id, today_str, session_clean),
                ).fetchone()
            if existing:
                return {
                    "success": True,
                    "marked": False,
                    "already_marked": True,
                    "cooldown_active": True,
                    "student": student,
                    "record": dict(existing),
                    "message": f"Attendance already marked for {student['name']} ({session_clean} session).",
                }
        _last_marked_attempt[key] = now_ts

    with get_connection() as conn:
        existing = conn.execute(
            """
            SELECT id, date, time, status, session_id
            FROM attendance
            WHERE student_id = ? AND date = ? AND session_id = ?
            """,
            (student_id, today_str, session_clean),
        ).fetchone()

        if existing:
            return {
                "success": True,
                "marked": False,
                "already_marked": True,
                "cooldown_active": False,
                "student": student,
                "record": dict(existing),
                "message": f"Attendance already marked for {student['name']} ({session_clean} session).",
            }

        try:
            cur = conn.execute(
                """
                INSERT INTO attendance (student_id, date, time, status, session_id, confidence)
                VALUES (?, ?, ?, 'Present', ?, ?)
                """,
                (student_id, today_str, now_str, session_clean, confidence),
            )
            record_id = int(cur.lastrowid)
        except sqlite3.IntegrityError:
            existing_row = conn.execute(
                """
                SELECT id, date, time, status, session_id
                FROM attendance
                WHERE student_id = ? AND date = ? AND session_id = ?
                """,
                (student_id, today_str, session_clean),
            ).fetchone()
            return {
                "success": True,
                "marked": False,
                "already_marked": True,
                "cooldown_active": False,
                "student": student,
                "record": dict(existing_row) if existing_row else None,
                "message": f"Attendance already marked for {student['name']} ({session_clean} session).",
            }

    return {
        "success": True,
        "marked": True,
        "already_marked": False,
        "cooldown_active": False,
        "student": student,
        "record": {
            "id": record_id,
            "student_id": student_id,
            "date": today_str,
            "time": now_str,
            "status": "Present",
            "session_id": session_clean,
            "confidence": confidence,
        },
        "message": "Attendance Marked Successfully!",
    }


def get_dashboard_stats() -> dict[str, Any]:
    """Compute live dashboard statistics, charts, and recent attendance from SQLite."""
    today = date.today()
    today_str = today.isoformat()

    with get_connection() as conn:
        total_students = int(
            conn.execute("SELECT COUNT(*) AS cnt FROM students").fetchone()["cnt"]
        )
        trained_students = int(
            conn.execute("SELECT COUNT(*) AS cnt FROM face_data").fetchone()["cnt"]
        )
        present_today = int(
            conn.execute(
                """
                SELECT COUNT(DISTINCT student_id) AS cnt
                FROM attendance
                WHERE date = ? AND status = 'Present'
                """,
                (today_str,),
            ).fetchone()["cnt"]
        )
        absent_today = max(0, total_students - present_today)
        attendance_pct = (
            round((present_today / total_students) * 100.0, 1)
            if total_students > 0
            else 0.0
        )

        recent_rows = conn.execute(
            """
            SELECT a.id, a.student_id, a.date, a.time, a.status, a.session_id, a.confidence,
                   s.name, s.enrollment_number, s.branch, s.semester, s.section
            FROM attendance a
            INNER JOIN students s ON s.id = a.student_id
            ORDER BY a.date DESC, a.time DESC, a.id DESC
            LIMIT 10
            """
        ).fetchall()

        branch_rows = conn.execute(
            """
            SELECT s.branch,
                   COUNT(DISTINCT s.id) AS total_students,
                   COUNT(DISTINCT CASE WHEN a.date = ? AND a.status = 'Present' THEN s.id END) AS present_count
            FROM students s
            LEFT JOIN attendance a ON a.student_id = s.id
            GROUP BY s.branch
            ORDER BY s.branch ASC
            """,
            (today_str,),
        ).fetchall()

        session_rows = conn.execute(
            """
            SELECT session_id, COUNT(DISTINCT student_id) AS count
            FROM attendance
            WHERE date = ? AND status = 'Present'
            GROUP BY session_id
            ORDER BY session_id ASC
            """,
            (today_str,),
        ).fetchall()

        # Last 7 days trend
        dates = [(today - timedelta(days=i)).isoformat() for i in range(6, -1, -1)]
        placeholders = ",".join("?" for _ in dates)
        trend_rows = conn.execute(
            f"""
            SELECT date, COUNT(DISTINCT student_id) AS present_count
            FROM attendance
            WHERE date IN ({placeholders}) AND status = 'Present'
            GROUP BY date
            """,
            dates,
        ).fetchall()
        trend_map = {r["date"]: int(r["present_count"]) for r in trend_rows}

    chart_labels: list[str] = []
    chart_present: list[int] = []
    chart_absent: list[int] = []
    for d in dates:
        dt_obj = datetime.strptime(d, "%Y-%m-%d")
        chart_labels.append(dt_obj.strftime("%b %d"))
        p = trend_map.get(d, 0)
        chart_present.append(p)
        chart_absent.append(max(0, total_students - p))

    return {
        "today_date": today_str,
        "total_students": total_students,
        "trained_students": trained_students,
        "present_today": present_today,
        "absent_today": absent_today,
        "attendance_percentage": attendance_pct,
        "recent_records": [dict(r) for r in recent_rows],
        "branch_summary": [dict(r) for r in branch_rows],
        "session_summary": [dict(r) for r in session_rows],
        "chart_7days": {
            "labels": chart_labels,
            "present": chart_present,
            "absent": chart_absent,
        },
    }


def get_attendance_records(
    search: str = "",
    filter_date: str = "",
    branch: str = "",
    semester: str = "",
    session_id: str = "",
    student_id: int | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Query attendance records joined with student metadata."""
    query = """
        SELECT a.id, a.student_id, a.date, a.time, a.status, a.session_id, a.confidence,
               s.name, s.enrollment_number, s.branch, s.semester, s.section, s.is_demo
        FROM attendance a
        INNER JOIN students s ON s.id = a.student_id
        WHERE 1=1
    """
    params: list[Any] = []
    if search:
        like = f"%{search.strip()}%"
        query += " AND (s.name LIKE ? OR s.enrollment_number LIKE ?)"
        params.extend([like, like])
    if filter_date:
        query += " AND a.date = ?"
        params.append(filter_date.strip())
    if branch:
        query += " AND s.branch = ?"
        params.append(branch.strip())
    if semester:
        query += " AND s.semester = ?"
        params.append(semester.strip())
    if session_id:
        query += " AND a.session_id = ?"
        params.append(session_id.strip())
    if student_id is not None:
        query += " AND a.student_id = ?"
        params.append(student_id)

    query += " ORDER BY a.date DESC, a.time DESC, a.id DESC LIMIT ?"
    params.append(limit)

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def get_distinct_filter_options() -> dict[str, list[str]]:
    """Return distinct branches, semesters, and sessions currently stored."""
    with get_connection() as conn:
        branches = [
            r["branch"]
            for r in conn.execute(
                "SELECT DISTINCT branch FROM students ORDER BY branch ASC"
            ).fetchall()
        ]
        semesters = [
            r["semester"]
            for r in conn.execute(
                "SELECT DISTINCT semester FROM students ORDER BY CAST(semester AS INTEGER) ASC, semester ASC"
            ).fetchall()
        ]
        sessions = [
            r["session_id"]
            for r in conn.execute(
                "SELECT DISTINCT session_id FROM attendance ORDER BY session_id ASC"
            ).fetchall()
        ]
    return {"branches": branches, "semesters": semesters, "sessions": sessions}


def get_student_attendance_history(student_id: int) -> dict[str, Any] | None:
    """Return a student's profile, attendance statistics, and full attendance history."""
    student = get_student_by_id(student_id)
    if not student:
        return None
    records = get_attendance_records(student_id=student_id, limit=1000)
    unique_days = len({r["date"] for r in records if r["status"] == "Present"})
    return {
        "student": student,
        "total_records": len(records),
        "days_present": unique_days,
        "records": records,
    }


def generate_daily_report(
    report_date: str, branch: str = "", semester: str = ""
) -> dict[str, Any]:
    """Generate a daily attendance report showing every matching student's status."""
    query = """
        SELECT s.id, s.name, s.enrollment_number, s.branch, s.semester, s.section,
               MAX(CASE WHEN a.status = 'Present' THEN a.time END) AS check_in_time,
               GROUP_CONCAT(DISTINCT a.session_id) AS sessions,
               CASE WHEN COUNT(a.id) > 0 THEN 'Present' ELSE 'Absent' END AS status
        FROM students s
        LEFT JOIN attendance a
               ON a.student_id = s.id AND a.date = ?
        WHERE 1=1
    """
    params: list[Any] = [report_date]
    if branch:
        query += " AND s.branch = ?"
        params.append(branch)
    if semester:
        query += " AND s.semester = ?"
        params.append(semester)
    query += " GROUP BY s.id ORDER BY status DESC, s.name ASC"

    with get_connection() as conn:
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]

    total = len(rows)
    present = sum(1 for r in rows if r["status"] == "Present")
    absent = total - present
    pct = round((present / total) * 100.0, 1) if total > 0 else 0.0

    return {
        "report_type": "daily",
        "date": report_date,
        "total_students": total,
        "present_count": present,
        "absent_count": absent,
        "attendance_percentage": pct,
        "rows": rows,
    }


def generate_monthly_report(
    month_str: str, branch: str = "", semester: str = ""
) -> dict[str, Any]:
    """Generate a monthly attendance summary per student for YYYY-MM."""
    month_like = f"{month_str}-%"
    with get_connection() as conn:
        # Count distinct active class dates recorded in this month.
        day_row = conn.execute(
            "SELECT COUNT(DISTINCT date) AS cnt FROM attendance WHERE date LIKE ?",
            (month_like,),
        ).fetchone()
        working_days = int(day_row["cnt"]) if day_row else 0

        query = """
            SELECT s.id, s.name, s.enrollment_number, s.branch, s.semester, s.section,
                   COUNT(DISTINCT CASE WHEN a.date LIKE ? AND a.status = 'Present' THEN a.date END) AS days_present
            FROM students s
            LEFT JOIN attendance a ON a.student_id = s.id
            WHERE 1=1
        """
        params: list[Any] = [month_like]
        if branch:
            query += " AND s.branch = ?"
            params.append(branch)
        if semester:
            query += " AND s.semester = ?"
            params.append(semester)
        query += " GROUP BY s.id ORDER BY s.name ASC"

        student_rows = [dict(r) for r in conn.execute(query, params).fetchall()]

    for row in student_rows:
        dp = int(row["days_present"])
        da = max(0, working_days - dp)
        row["working_days"] = working_days
        row["days_absent"] = da
        row["attendance_percentage"] = (
            round((dp / working_days) * 100.0, 1) if working_days > 0 else 0.0
        )

    total_students = len(student_rows)
    avg_pct = (
        round(sum(r["attendance_percentage"] for r in student_rows) / total_students, 1)
        if total_students > 0
        else 0.0
    )
    total_present_instances = sum(r["days_present"] for r in student_rows)
    total_absent_instances = sum(r["days_absent"] for r in student_rows)

    return {
        "report_type": "monthly",
        "month": month_str,
        "working_days": working_days,
        "total_students": total_students,
        "present_count": total_present_instances,
        "absent_count": total_absent_instances,
        "attendance_percentage": avg_pct,
        "rows": student_rows,
    }


def generate_student_report(
    student_id: int, start_date: str = "", end_date: str = ""
) -> dict[str, Any] | None:
    """Generate an individual student attendance report within optional date bounds."""
    student = get_student_by_id(student_id)
    if not student:
        return None

    query = """
        SELECT a.id, a.date, a.time, a.status, a.session_id, a.confidence
        FROM attendance a
        WHERE a.student_id = ?
    """
    params: list[Any] = [student_id]
    if start_date:
        query += " AND a.date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND a.date <= ?"
        params.append(end_date)
    query += " ORDER BY a.date DESC, a.time DESC"

    with get_connection() as conn:
        rows = [dict(r) for r in conn.execute(query, params).fetchall()]
        # Compare against total recorded class dates in the same window.
        total_days_q = "SELECT COUNT(DISTINCT date) AS cnt FROM attendance WHERE 1=1"
        td_params: list[Any] = []
        if start_date:
            total_days_q += " AND date >= ?"
            td_params.append(start_date)
        if end_date:
            total_days_q += " AND date <= ?"
            td_params.append(end_date)
        total_recorded_days = int(
            conn.execute(total_days_q, td_params).fetchone()["cnt"]
        )

    days_present = len({r["date"] for r in rows if r["status"] == "Present"})
    days_absent = max(0, total_recorded_days - days_present)
    pct = (
        round((days_present / total_recorded_days) * 100.0, 1)
        if total_recorded_days > 0
        else 0.0
    )

    return {
        "report_type": "individual",
        "student": student,
        "total_recorded_days": total_recorded_days,
        "present_count": days_present,
        "absent_count": days_absent,
        "attendance_percentage": pct,
        "rows": rows,
    }


def export_rows_to_csv(headers: list[str], rows: list[list[Any]]) -> bytes:
    """Serialize tabular data into UTF-8 CSV bytes with Excel BOM."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([_sanitize_spreadsheet_cell(h) for h in headers])
    for row in rows:
        writer.writerow([_sanitize_spreadsheet_cell(cell) for cell in row])
    return output.getvalue().encode("utf-8-sig")


def _col_letter(col_idx: int) -> str:
    """Convert 1-based column index to Excel column letters (e.g., 1 -> A, 27 -> AA)."""
    letters = []
    while col_idx > 0:
        col_idx, rem = divmod(col_idx - 1, 26)
        letters.append(chr(65 + rem))
    return "".join(reversed(letters))


def export_rows_to_xlsx(
    headers: list[str], rows: list[list[Any]], sheet_title: str = "Attendance Report"
) -> bytes:
    """Build a standard OOXML .xlsx spreadsheet in memory without external dependencies."""
    all_rows = [headers] + rows
    safe_title = (sheet_title or "Report")[:31].replace("/", "-").replace("\\", "-")

    # Calculate approximate column widths.
    col_widths: list[float] = []
    for c_idx in range(len(headers)):
        max_len = max(
            (len(str(r[c_idx])) if c_idx < len(r) and r[c_idx] is not None else 0)
            for r in all_rows
        )
        col_widths.append(min(max(max_len + 4, 12), 45))

    cols_xml = "".join(
        f'<col min="{i}" max="{i}" width="{w:.1f}" customWidth="1"/>'
        for i, w in enumerate(col_widths, start=1)
    )

    sheet_rows_xml: list[str] = []
    for r_idx, row in enumerate(all_rows, start=1):
        style_attr = ' s="1"' if r_idx == 1 else ""
        cells_xml: list[str] = []
        for c_idx, val in enumerate(row, start=1):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if isinstance(val, (int, float)) and not isinstance(val, bool) and r_idx > 1:
                cells_xml.append(f'<c r="{ref}" t="n"><v>{val}</v></c>')
            else:
                text = xml_escape(_sanitize_spreadsheet_cell(val))
                cells_xml.append(
                    f'<c r="{ref}" t="inlineStr"{style_attr}><is><t>{text}</t></is></c>'
                )
        sheet_rows_xml.append(f'<row r="{r_idx}">{"".join(cells_xml)}</row>')

    worksheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<cols>{cols_xml}</cols>"
        f'<sheetData>{"".join(sheet_rows_xml)}</sheetData>'
        "</worksheet>"
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><color rgb="FFFFFFFF"/><sz val="11"/><name val="Calibri"/></font>'
        "</fonts>"
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF0F2547"/></patternFill></fill>'
        "</fills>"
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{xml_escape(safe_title)}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        "</Types>"
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        'Target="styles.xml"/>'
        "</Relationships>"
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/worksheets/sheet1.xml", worksheet_xml)
    return buffer.getvalue()
