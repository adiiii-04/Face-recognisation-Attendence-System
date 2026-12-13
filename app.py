"""Main Flask application for FACEATTEND AI - Face Recognition Attendance Management System."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
from datetime import date, datetime, timedelta
from functools import wraps
from typing import Any, Callable

from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from attendance import (
    export_rows_to_csv,
    export_rows_to_xlsx,
    generate_daily_report,
    generate_monthly_report,
    generate_student_report,
    get_attendance_records,
    get_dashboard_stats,
    get_distinct_filter_options,
    get_student_attendance_history,
    mark_student_attendance,
)
from database import (
    clear_demo_data,
    get_all_students,
    get_connection,
    get_db_path,
    get_settings,
    get_student_by_id,
    has_demo_data,
    init_db,
    seed_demo_data,
    update_admin_password,
    update_setting,
    verify_admin_credentials,
)
from face_recognition_module import (
    delete_student_biometrics,
    recognize_faces_in_frame,
    save_student_faces_and_train,
    validate_single_face,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BRANCH_OPTIONS = ["CSE", "IT", "AI & ML", "ECE", "EE", "ME", "CE", "Data Science"]
SEMESTER_OPTIONS = ["1", "2", "3", "4", "5", "6", "7", "8"]
SECTION_OPTIONS = ["A", "B", "C", "D"]
SESSION_OPTIONS = ["Morning", "Afternoon", "Evening", "Lab"]

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
ENROLL_REGEX = re.compile(r"^[A-Za-z0-9_-]{3,32}$")


def _load_or_create_secret_key() -> str:
    """Return a persistent secret key so sessions survive server restarts."""
    env_key = os.environ.get("FACEATTEND_SECRET_KEY")
    if env_key:
        return env_key
    if os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV"):
        seed = (
            os.environ.get("VERCEL_PROJECT_PRODUCTION_URL")
            or os.environ.get("VERCEL_URL")
            or os.environ.get("VERCEL_GIT_COMMIT_SHA")
            or "faceattend-vercel-session-key"
        )
        return hashlib.sha256(f"faceattend:{seed}".encode("utf-8")).hexdigest()
    db_dir = os.path.dirname(get_db_path())
    os.makedirs(db_dir, exist_ok=True)
    key_file = os.path.join(db_dir, ".secret_key")
    if os.path.exists(key_file):
        with open(key_file, "r", encoding="utf-8") as fh:
            key = fh.read().strip()
            if key:
                return key
    key = secrets.token_hex(32)
    with open(key_file, "w", encoding="utf-8") as fh:
        fh.write(key)
    return key


def create_app() -> Flask:
    """Create and configure the Flask application."""
    app = Flask(
        __name__,
        template_folder=os.path.join(BASE_DIR, "templates"),
        static_folder=os.path.join(BASE_DIR, "static"),
    )
    app.secret_key = _load_or_create_secret_key()
    app.config.update(
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=8),
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
    )

    init_db()

    def get_csrf_token() -> str:
        if "_csrf_token" not in session:
            session["_csrf_token"] = secrets.token_urlsafe(32)
        return session["_csrf_token"]

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {
            "csrf_token": get_csrf_token,
            "current_admin": session.get("admin_username"),
            "demo_active": has_demo_data(),
            "branch_options": BRANCH_OPTIONS,
            "semester_options": SEMESTER_OPTIONS,
            "section_options": SECTION_OPTIONS,
            "session_options": SESSION_OPTIONS,
        }

    @app.before_request
    def csrf_protect() -> Any:
        if request.method in ("POST", "PUT", "PATCH", "DELETE"):
            expected = session.get("_csrf_token")
            provided = (
                request.headers.get("X-CSRF-Token")
                or request.form.get("csrf_token")
            )
            if not provided and request.is_json:
                payload = request.get_json(silent=True) or {}
                if isinstance(payload, dict):
                    provided = payload.get("csrf_token")

            if not expected or not provided or not secrets.compare_digest(
                str(expected), str(provided)
            ):
                if request.path.startswith("/api/"):
                    return jsonify({"success": False, "error": "Invalid or missing CSRF token."}), 403
                abort(403, description="CSRF validation failed. Please refresh and try again.")
        return None

    def login_required(view_func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(view_func)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if not session.get("admin_id"):
                if request.path.startswith("/api/"):
                    return jsonify({"success": False, "error": "Authentication required."}), 401
                flash("Please sign in to access the admin dashboard.", "warning")
                return redirect(url_for("login", next=request.path))
            return view_func(*args, **kwargs)

        return wrapped

    @app.route("/")
    def index() -> Any:
        if session.get("admin_id"):
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/login", methods=["GET", "POST"])
    def login() -> Any:
        if session.get("admin_id"):
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = (request.form.get("username") or "").strip()
            password = request.form.get("password") or ""
            if not username or not password:
                flash("Username and password are required.", "danger")
                return render_template("login.html"), 400

            admin = verify_admin_credentials(username, password)
            if admin:
                session.clear()
                session.permanent = True
                session["admin_id"] = int(admin["id"])
                session["admin_username"] = admin["username"]
                session["_csrf_token"] = secrets.token_urlsafe(32)
                flash(f"Welcome back, {admin['username']}!", "success")
                next_url = request.args.get("next")
                if next_url and next_url.startswith("/") and not next_url.startswith("//"):
                    return redirect(next_url)
                return redirect(url_for("dashboard"))

            flash("Invalid username or password.", "danger")
            return render_template("login.html"), 401

        return render_template("login.html")

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout() -> Any:
        session.clear()
        flash("You have been logged out securely.", "info")
        return redirect(url_for("login"))

    @app.route("/change-password", methods=["POST"])
    @login_required
    def change_password() -> Any:
        current_pw = request.form.get("current_password") or ""
        new_pw = request.form.get("new_password") or ""
        confirm_pw = request.form.get("confirm_password") or ""

        if new_pw != confirm_pw:
            flash("New password and confirmation do not match.", "danger")
            return redirect(request.referrer or url_for("dashboard"))

        ok, msg = update_admin_password(int(session["admin_id"]), current_pw, new_pw)
        flash(msg, "success" if ok else "danger")
        return redirect(request.referrer or url_for("dashboard"))

    @app.route("/dashboard")
    @login_required
    def dashboard() -> Any:
        stats = get_dashboard_stats()
        return render_template("dashboard.html", stats=stats, active_page="dashboard")

    @app.route("/register-student")
    @login_required
    def register_student_page() -> Any:
        return render_template("register_student.html", active_page="register_student")

    @app.route("/mark-attendance")
    @login_required
    def mark_attendance_page() -> Any:
        settings = get_settings()
        today_str = date.today().isoformat()
        today_records = get_attendance_records(filter_date=today_str, limit=50)
        return render_template(
            "mark_attendance.html",
            active_page="mark_attendance",
            settings=settings,
            today_records=today_records,
            today_date=today_str,
        )

    @app.route("/attendance")
    @login_required
    def attendance_records_page() -> Any:
        search = (request.args.get("search") or "").strip()
        filter_date = (request.args.get("date") or "").strip()
        branch = (request.args.get("branch") or "").strip()
        semester = (request.args.get("semester") or "").strip()
        session_id = (request.args.get("session_id") or "").strip()

        records = get_attendance_records(
            search=search,
            filter_date=filter_date,
            branch=branch,
            semester=semester,
            session_id=session_id,
        )
        filters = get_distinct_filter_options()
        return render_template(
            "attendance_records.html",
            active_page="attendance",
            records=records,
            filters=filters,
            search=search,
            filter_date=filter_date,
            selected_branch=branch,
            selected_semester=semester,
            selected_session=session_id,
        )

    @app.route("/students")
    @login_required
    def students_page() -> Any:
        search = (request.args.get("search") or "").strip()
        branch = (request.args.get("branch") or "").strip()
        semester = (request.args.get("semester") or "").strip()
        students = get_all_students(search=search, branch=branch, semester=semester)
        filters = get_distinct_filter_options()
        return render_template(
            "students.html",
            active_page="students",
            students=students,
            filters=filters,
            search=search,
            selected_branch=branch,
            selected_semester=semester,
        )

    @app.route("/reports")
    @login_required
    def reports_page() -> Any:
        report_type = (request.args.get("report_type") or "daily").strip()
        report_date = (request.args.get("date") or date.today().isoformat()).strip()
        report_month = (request.args.get("month") or date.today().strftime("%Y-%m")).strip()
        branch = (request.args.get("branch") or "").strip()
        semester = (request.args.get("semester") or "").strip()
        student_id_raw = (request.args.get("student_id") or "").strip()
        start_date = (request.args.get("start_date") or "").strip()
        end_date = (request.args.get("end_date") or "").strip()

        all_students = get_all_students()
        filters = get_distinct_filter_options()

        report_data: dict[str, Any] | None = None
        selected_student_id: int | None = None

        if report_type == "monthly":
            report_data = generate_monthly_report(
                report_month, branch=branch, semester=semester
            )
        elif report_type == "individual":
            if student_id_raw.isdigit():
                selected_student_id = int(student_id_raw)
            elif all_students:
                selected_student_id = int(all_students[0]["id"])
            if selected_student_id is not None:
                report_data = generate_student_report(
                    selected_student_id, start_date=start_date, end_date=end_date
                )
        else:
            report_type = "daily"
            report_data = generate_daily_report(
                report_date, branch=branch, semester=semester
            )

        return render_template(
            "reports.html",
            active_page="reports",
            report_type=report_type,
            report_date=report_date,
            report_month=report_month,
            selected_branch=branch,
            selected_semester=semester,
            selected_student_id=selected_student_id,
            start_date=start_date,
            end_date=end_date,
            all_students=all_students,
            filters=filters,
            report_data=report_data,
        )

    @app.route("/reports/export")
    @login_required
    def export_report() -> Any:
        fmt = (request.args.get("format") or "csv").lower()
        report_type = (request.args.get("report_type") or "daily").strip()
        report_date = (request.args.get("date") or date.today().isoformat()).strip()
        report_month = (request.args.get("month") or date.today().strftime("%Y-%m")).strip()
        branch = (request.args.get("branch") or "").strip()
        semester = (request.args.get("semester") or "").strip()
        student_id_raw = (request.args.get("student_id") or "").strip()
        start_date = (request.args.get("start_date") or "").strip()
        end_date = (request.args.get("end_date") or "").strip()

        if report_type == "monthly":
            data = generate_monthly_report(report_month, branch=branch, semester=semester)
            headers = [
                "Student Name",
                "Enrollment Number",
                "Branch",
                "Semester",
                "Section",
                "Days Present",
                "Days Absent",
                "Working Days",
                "Attendance %",
            ]
            rows = [
                [
                    r["name"],
                    r["enrollment_number"],
                    r["branch"],
                    r["semester"],
                    r["section"],
                    r["days_present"],
                    r["days_absent"],
                    r["working_days"],
                    r["attendance_percentage"],
                ]
                for r in data["rows"]
            ]
            filename_base = f"monthly_attendance_{report_month}"
            sheet_title = f"Monthly {report_month}"

        elif report_type == "individual":
            if not student_id_raw.isdigit():
                flash("Select a student to export an individual report.", "warning")
                return redirect(url_for("reports_page", report_type="individual"))
            data = generate_student_report(
                int(student_id_raw), start_date=start_date, end_date=end_date
            )
            if not data:
                flash("Selected student was not found.", "danger")
                return redirect(url_for("reports_page", report_type="individual"))
            stu = data["student"]
            headers = [
                "Student Name",
                "Enrollment Number",
                "Branch",
                "Date",
                "Time",
                "Session",
                "Status",
                "Confidence Score",
            ]
            rows = [
                [
                    stu["name"],
                    stu["enrollment_number"],
                    stu["branch"],
                    r["date"],
                    r["time"],
                    r["session_id"],
                    r["status"],
                    r["confidence"] if r["confidence"] is not None else "N/A",
                ]
                for r in data["rows"]
            ]
            filename_base = f"student_attendance_{stu['enrollment_number']}"
            sheet_title = stu["enrollment_number"]

        else:
            data = generate_daily_report(report_date, branch=branch, semester=semester)
            headers = [
                "Student Name",
                "Enrollment Number",
                "Branch",
                "Semester",
                "Section",
                "Date",
                "Check-In Time",
                "Sessions",
                "Status",
            ]
            rows = [
                [
                    r["name"],
                    r["enrollment_number"],
                    r["branch"],
                    r["semester"],
                    r["section"],
                    report_date,
                    r["check_in_time"] or "-",
                    r["sessions"] or "-",
                    r["status"],
                ]
                for r in data["rows"]
            ]
            filename_base = f"daily_attendance_{report_date}"
            sheet_title = f"Daily {report_date}"

        if fmt == "xlsx":
            content = export_rows_to_xlsx(headers, rows, sheet_title=sheet_title)
            return Response(
                content,
                mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                headers={
                    "Content-Disposition": f'attachment; filename="{filename_base}.xlsx"'
                },
            )

        content = export_rows_to_csv(headers, rows)
        return Response(
            content,
            mimetype="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{filename_base}.csv"'
            },
        )

    # ------------------------------------------------------------------
    # JSON API ENDPOINTS
    # ------------------------------------------------------------------

    @app.route("/api/detect_face", methods=["POST"])
    @login_required
    def api_detect_face() -> Any:
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image") or ""
        result = validate_single_face(image_data)
        return jsonify(
            {
                "valid": bool(result["valid"]),
                "message": result["message"],
                "boxes": result.get("boxes", []),
            }
        )

    @app.route("/api/register_student", methods=["POST"])
    @login_required
    def api_register_student() -> Any:
        payload = request.get_json(silent=True) or {}

        name = (payload.get("name") or "").strip()
        enrollment = (payload.get("enrollment_number") or "").strip().upper()
        branch = (payload.get("branch") or "").strip()
        semester = (payload.get("semester") or "").strip()
        section = (payload.get("section") or "").strip().upper()
        email = (payload.get("email") or "").strip()
        consent = bool(payload.get("consent"))
        frames = payload.get("frames") or []

        if len(name) < 2 or len(name) > 80:
            return jsonify({"success": False, "error": "Enter a valid student name (2-80 characters)."}), 400
        if not ENROLL_REGEX.match(enrollment):
            return jsonify({"success": False, "error": "Enrollment number must be 3-32 alphanumeric characters (or - / _)."}), 400
        if not branch or len(branch) > 40:
            return jsonify({"success": False, "error": "Please select a valid branch."}), 400
        if semester not in SEMESTER_OPTIONS:
            return jsonify({"success": False, "error": "Please select a valid semester (1-8)."}), 400
        if not section or len(section) > 5:
            return jsonify({"success": False, "error": "Please select a valid section."}), 400
        if email and not EMAIL_REGEX.match(email):
            return jsonify({"success": False, "error": "Enter a valid email address or leave it blank."}), 400
        if not consent:
            return jsonify({"success": False, "error": "Explicit student consent is required before collecting biometric face data."}), 400
        if not isinstance(frames, list) or len(frames) < 3:
            return jsonify({"success": False, "error": "Capture at least 3 clear face samples before registering."}), 400

        consent_ts = datetime.now().isoformat(timespec="seconds")

        with get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM students WHERE enrollment_number = ?", (enrollment,)
            ).fetchone()
            if existing:
                return jsonify({"success": False, "error": f"Enrollment number {enrollment} is already registered."}), 409

            cur = conn.execute(
                """
                INSERT INTO students
                    (name, enrollment_number, branch, semester, section, email,
                     consent_given, consent_timestamp, is_demo)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?, 0)
                """,
                (name, enrollment, branch, semester, section, email, consent_ts),
            )
            student_id = int(cur.lastrowid)

        try:
            train_res = save_student_faces_and_train(student_id, frames)
        except Exception as exc:
            with get_connection() as conn:
                conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
            return jsonify({"success": False, "error": f"Biometric processing error: {exc}"}), 500

        if not train_res["success"]:
            with get_connection() as conn:
                conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
            return jsonify({"success": False, "error": train_res["message"]}), 400

        return jsonify(
            {
                "success": True,
                "message": f"Student {name} ({enrollment}) registered and facial recognition model trained successfully!",
                "student_id": student_id,
                "sample_count": train_res["sample_count"],
                "trained_students": train_res["trained_students"],
            }
        ), 201

    @app.route("/api/recognize_attendance", methods=["POST"])
    @login_required
    def api_recognize_attendance() -> Any:
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image") or ""
        session_id = (payload.get("session_id") or "Morning").strip()

        settings = get_settings()
        try:
            threshold = float(payload.get("confidence_threshold", settings.get("confidence_threshold", 65.0)))
        except (TypeError, ValueError):
            threshold = 65.0
        threshold = max(30.0, min(110.0, threshold))

        try:
            cooldown = int(settings.get("cooldown_seconds", 10))
        except (TypeError, ValueError):
            cooldown = 10

        rec_result = recognize_faces_in_frame(image_data, confidence_threshold=threshold)
        if not rec_result.get("success"):
            return jsonify(rec_result), 400

        if not rec_result.get("face_detected"):
            return jsonify(
                {
                    "success": True,
                    "face_detected": False,
                    "faces": [],
                    "status_type": "waiting",
                    "message": "No face detected in frame.",
                }
            )

        faces = rec_result["faces"]
        primary_face = faces[0]

        if not primary_face["recognized"]:
            return jsonify(
                {
                    "success": True,
                    "face_detected": True,
                    "recognized": False,
                    "faces": faces,
                    "status_type": "unknown",
                    "recognition_status": "Not Recognized",
                    "attendance_status": "Not Marked",
                    "message": "Student Not Recognized. Please Register First.",
                }
            )

        student = primary_face["student"]
        att_res = mark_student_attendance(
            student_id=int(student["id"]),
            session_id=session_id,
            confidence=primary_face["match_score"],
            cooldown_seconds=cooldown,
        )

        return jsonify(
            {
                "success": True,
                "face_detected": True,
                "recognized": True,
                "faces": faces,
                "student": student,
                "match_score": primary_face["match_score"],
                "distance": primary_face["distance"],
                "recognition_status": "Recognized",
                "attendance_status": "Present",
                "marked": att_res["marked"],
                "already_marked": att_res["already_marked"],
                "record": att_res.get("record"),
                "status_type": "success" if att_res["marked"] else "info",
                "message": att_res["message"],
            }
        )

    @app.route("/api/settings", methods=["POST"])
    @login_required
    def api_update_settings() -> Any:
        payload = request.get_json(silent=True) or {}
        if "confidence_threshold" in payload:
            try:
                val = float(payload["confidence_threshold"])
                if not 30.0 <= val <= 110.0:
                    return jsonify({"success": False, "error": "Threshold must be between 30 and 110."}), 400
                update_setting("confidence_threshold", f"{val:.1f}")
            except (TypeError, ValueError):
                return jsonify({"success": False, "error": "Invalid confidence threshold."}), 400

        if "cooldown_seconds" in payload:
            try:
                cd = int(payload["cooldown_seconds"])
                if not 1 <= cd <= 120:
                    return jsonify({"success": False, "error": "Cooldown must be between 1 and 120 seconds."}), 400
                update_setting("cooldown_seconds", str(cd))
            except (TypeError, ValueError):
                return jsonify({"success": False, "error": "Invalid cooldown value."}), 400

        if "default_session" in payload:
            sess = str(payload["default_session"]).strip()[:40]
            if sess:
                update_setting("default_session", sess)

        return jsonify({"success": True, "settings": get_settings()})

    @app.route("/api/dashboard/stats")
    @login_required
    def api_dashboard_stats() -> Any:
        return jsonify({"success": True, "stats": get_dashboard_stats()})

    @app.route("/api/student/<int:student_id>/history")
    @login_required
    def api_student_history(student_id: int) -> Any:
        history = get_student_attendance_history(student_id)
        if not history:
            return jsonify({"success": False, "error": "Student not found."}), 404
        return jsonify({"success": True, **history})

    @app.route("/api/student/<int:student_id>/update", methods=["POST"])
    @login_required
    def api_update_student(student_id: int) -> Any:
        payload = request.get_json(silent=True) or request.form
        name = (payload.get("name") or "").strip()
        enrollment = (payload.get("enrollment_number") or "").strip().upper()
        branch = (payload.get("branch") or "").strip()
        semester = (payload.get("semester") or "").strip()
        section = (payload.get("section") or "").strip().upper()
        email = (payload.get("email") or "").strip()

        if len(name) < 2 or len(name) > 80:
            return jsonify({"success": False, "error": "Invalid student name."}), 400
        if not ENROLL_REGEX.match(enrollment):
            return jsonify({"success": False, "error": "Invalid enrollment number."}), 400
        if not branch or semester not in SEMESTER_OPTIONS or not section:
            return jsonify({"success": False, "error": "Invalid branch, semester, or section."}), 400
        if email and not EMAIL_REGEX.match(email):
            return jsonify({"success": False, "error": "Invalid email address."}), 400

        with get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM students WHERE enrollment_number = ? AND id != ?",
                (enrollment, student_id),
            ).fetchone()
            if existing:
                return jsonify({"success": False, "error": "Another student already uses that enrollment number."}), 409

            cur = conn.execute(
                """
                UPDATE students
                SET name = ?, enrollment_number = ?, branch = ?, semester = ?, section = ?, email = ?
                WHERE id = ?
                """,
                (name, enrollment, branch, semester, section, email, student_id),
            )
            if cur.rowcount == 0:
                return jsonify({"success": False, "error": "Student not found."}), 404

        return jsonify(
            {
                "success": True,
                "message": "Student information updated successfully.",
                "student": get_student_by_id(student_id),
            }
        )

    @app.route("/api/student/<int:student_id>/delete", methods=["POST"])
    @login_required
    def api_delete_student(student_id: int) -> Any:
        student = get_student_by_id(student_id)
        if not student:
            return jsonify({"success": False, "error": "Student not found."}), 404

        delete_student_biometrics(student_id)
        with get_connection() as conn:
            conn.execute("DELETE FROM students WHERE id = ?", (student_id,))

        return jsonify(
            {
                "success": True,
                "message": f"Deleted {student['name']} and purged associated biometric data.",
            }
        )

    @app.route("/api/attendance/<int:record_id>/delete", methods=["POST"])
    @login_required
    def api_delete_attendance(record_id: int) -> Any:
        with get_connection() as conn:
            cur = conn.execute("DELETE FROM attendance WHERE id = ?", (record_id,))
            if cur.rowcount == 0:
                return jsonify({"success": False, "error": "Attendance record not found."}), 404
        return jsonify({"success": True, "message": "Attendance record deleted."})

    @app.route("/api/demo/seed", methods=["POST"])
    @login_required
    def api_seed_demo() -> Any:
        res = seed_demo_data()
        return jsonify(
            {
                "success": True,
                "message": (
                    f"Demo data ready ({res['students_added']} sample students, "
                    f"{res['attendance_added']} attendance records added)."
                ),
                **res,
            }
        )

    @app.route("/api/demo/clear", methods=["POST"])
    @login_required
    def api_clear_demo() -> Any:
        removed = clear_demo_data()
        return jsonify(
            {
                "success": True,
                "message": f"Cleared {removed} synthetic demo student records.",
                "removed": removed,
            }
        )

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
