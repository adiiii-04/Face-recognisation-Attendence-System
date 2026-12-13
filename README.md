# FACEATTEND AI — AI-Based Face Recognition Attendance Management System

**FACEATTEND AI** is a full-stack, consent-driven, AI-powered student attendance management web application built with **Python, Flask, OpenCV (Haar Cascade + LBPH Face Recognizer), SQLite, HTML5, CSS3, JavaScript, and Bootstrap 5**.

It automates classroom attendance by detecting and recognizing registered student faces from a live webcam feed, marking attendance in SQLite with duplicate-entry prevention, and providing real-time analytics, student management, and CSV/Excel reporting.

---

## 1. Project Objectives

- Automate traditional manual roll-call attendance using real-time computer vision.
- Identify registered students accurately via **OpenCV Haar Cascade** face detection and **LBPH (Local Binary Patterns Histograms)** recognition.
- Prevent duplicate attendance entries for the same student on the same date and session.
- Enforce consent-based biometric registration and private storage of facial datasets.
- Provide an intuitive Admin Dashboard with live statistics, attendance logs, student management, and downloadable Daily, Monthly, and Individual reports.

---

## 2. Key Features

- **Secure Admin Authentication:** Salted password hashing (`Werkzeug`), HTTP-only session management, CSRF token validation on all mutations, and in-app password change.
- **Live Admin Dashboard:** Real-time SQLite statistics (Registered Students, Present Today, Absent Today, Attendance Rate), 7-day attendance trend chart, department-wise summary, and recent check-ins.
- **Consent-Based Student Registration:** Explicit consent confirmation before webcam activation, live single-face validation, multi-frame capture, private biometric storage, and automatic LBPH model retraining.
- **Live "Mark Attendance" Module:** Browser webcam permission flow (`getUserMedia`), real-time bounding-box overlay, configurable LBPH confidence threshold, per-student cooldown, automatic duplicate prevention, and clear rejection of unknown faces.
- **Student & Biometric Management:** Search, filter, edit student details, view individual attendance history, and permanently delete students along with their private face dataset and model weights.
- **Attendance Records & Reports:** Filter by name, enrollment number, date, branch, semester, and session; generate **Daily**, **Monthly**, and **Individual** reports and export to **CSV** or **Excel (`.xlsx`)**.
- **Demo Sample Data Mode:** One-click synthetic sample dataset for demonstrating analytics and reports without collecting real student biometrics.

---

## 3. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | HTML5, CSS3, JavaScript (ES6), Bootstrap 5, Bootstrap Icons, Chart.js |
| **Backend** | Python 3.10+, Flask 3.x, Werkzeug Security |
| **AI / Computer Vision** | OpenCV (`opencv-contrib-python`), Haar Cascade (`haarcascade_frontalface_default.xml`), LBPH Face Recognizer (`cv2.face.LBPHFaceRecognizer_create`), NumPy |
| **Database** | SQLite 3 (`PRAGMA foreign_keys = ON`) |
| **Exports** | Python `csv` (UTF-8 BOM) & OOXML `.xlsx` spreadsheet generator |

---

## 4. System Architecture

```text
+-------------------------------------------------------------------+
|                     ADMIN BROWSER (Frontend)                      |
|  Bootstrap 5 UI  |  HTML5 <video> + <canvas>  |  Fetch API + CSRF |
+---------------------------------+---------------------------------+
                                  | HTTPS / HTTP (JSON & Forms)
                                  v
+-------------------------------------------------------------------+
|                    FLASK WEB SERVER (app.py)                      |
|  Auth & Session Guard | CSRF Middleware | Input Validation | APIs |
+-----------+---------------------+---------------------+-----------+
            |                     |                     |
            v                     v                     v
+-------------------+   +-------------------+   +-------------------+
| face_recognition  |   |   attendance.py   |   |    database.py    |
|    _module.py     |   |  Cooldown, Dup    |   |  SQLite CRUD &    |
| Haar + LBPH Model |   |  Check, Reports,  |   |  Password Hashing |
|                   |   |  CSV/XLSX Export  |   |                   |
+---------+---------+   +---------+---------+   +---------+---------+
          |                       |                       |
          v                       +-----------+-----------+
+-------------------+                         |
| Private Storage   |                         v
| dataset/          |               +-------------------+
| trained_model/    |               |     SQLite DB     |
| (Not web-served)  |               | face_attendance.db|
+-------------------+               +-------------------+
```

### Recognition & Attendance Flowchart

```text
[Admin Opens "Mark Attendance"]
              |
              v
[Click "Start Camera" -> Browser Requests Webcam Permission]
              |
      +-------+-------+
      | Denied/Error  | Granted
      v               v
[Show Clear       [Capture Frame -> Send to /api/recognize_attendance]
 Camera Error]                    |
                                  v
                  [OpenCV Haar Cascade Detects Face]
                                  |
                      +-----------+-----------+
                      | No Face               | Face Found
                      v                       v
               [Keep Scanning]    [LBPH Predicts (label, distance)]
                                              |
                              +---------------+---------------+
                              | distance > threshold          | distance <= threshold
                              v                               v
                [Display: "Student Not           [Lookup Student in SQLite]
                 Recognized. Please                           |
                 Register First."]                [Check Duplicate (student, date, session)]
                                                              |
                                                  +-----------+-----------+
                                                  | Already Marked        | New Entry
                                                  v                       v
                                    [Show Info: Already       [INSERT Attendance Record
                                     Marked for Session]       & Show: "Attendance Marked
                                                               Successfully!"]
```

---

## 5. Folder Structure

```text
face_attendance_system/
│
├── app.py                        # Flask routes, auth, CSRF, JSON APIs
├── database.py                   # SQLite schema, connection manager, admin & demo helpers
├── face_recognition_module.py    # Haar Cascade detection & LBPH model training/inference
├── attendance.py                 # Attendance marking, cooldown, stats, reports, CSV/XLSX export
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── .gitignore                    # Excludes dataset/, trained_model/, and database/
│
├── templates/
│   ├── base.html                 # Sidebar layout, modals, toast container
│   ├── login.html                # Admin authentication page
│   ├── dashboard.html            # Live stats, 7-day chart, quick actions
│   ├── register_student.html     # Consent form & live multi-frame face capture
│   ├── mark_attendance.html      # Real-time webcam recognition & attendance logging
│   ├── attendance_records.html   # Searchable & filterable attendance log
│   ├── students.html             # Student CRUD, history, and biometric purge
│   └── reports.html              # Daily, Monthly, Individual reports + CSV/Excel export
│
├── static/
│   ├── css/style.css             # Dark blue, white & light blue responsive theme
│   ├── js/main.js                # CSRF fetch wrapper, toasts, history modal, camera errors
│   └── images/logo.svg           # FACEATTEND AI vector logo
│
├── dataset/                      # Private cropped face ROIs (never served publicly)
├── trained_model/                # Persisted OpenCV lbph_model.yml (never served publicly)
└── database/                     # SQLite database file (face_attendance.db)
```

---

## 6. Installation & How to Run

### Prerequisites
- Python **3.10+** (tested on Python 3.14)
- A working webcam (for live registration and recognition)
- Modern web browser (Chrome, Edge, or Firefox)

### Setup Steps

1. **Navigate to the project directory:**
   ```bash
   cd face_attendance_system
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application:**
   ```bash
   python app.py
   ```

5. **Open in browser:**
   Visit `http://127.0.0.1:5000`

### Default Demo Admin Credentials

- **Username:** `admin`
- **Password:** `Admin@123`

#### How to Change Admin Credentials
1. **Recommended (via UI):** Sign in and click the **Key icon** in the bottom-left sidebar footer to change the password securely.
2. **Via Environment Variables (before first launch / fresh DB):**
   ```bash
   set FACEATTEND_ADMIN_USER=your_admin
   set FACEATTEND_ADMIN_PASS=YourStrongPassword123
   python app.py
   ```

---

## 7. User Guide

### How to Register a Student
1. Log in and open **Register Student** from the sidebar.
2. Fill in **Student Name**, **Enrollment Number**, **Branch**, **Semester**, **Section**, and optional **Email ID**.
3. Review the privacy notice and check the **Explicit Biometric Consent** box.
4. Click **Start Camera** and grant browser webcam permission.
5. Position the student's face inside the oval guide and click **Auto Capture (8 Samples)** (minimum 3 validated single-face frames).
6. Click **Register Student & Train Model** to save the student, store private face samples, and update the LBPH recognizer.

### How to Mark Attendance
1. Open **Mark Attendance** from the sidebar.
2. Choose the active **Session** (`Morning`, `Afternoon`, `Evening`, or `Lab`) and adjust the **LBPH Distance Threshold** if needed (default `65.0`; lower values require stricter matches).
3. Click **Start Camera** and grant webcam access.
4. When a registered student faces the camera:
   - Their bounding box turns green with their name and match score.
   - Student Name, Enrollment Number, `Recognized`, and `Present` appear on screen.
   - Attendance is automatically saved to SQLite with a green **"Attendance Marked Successfully!"** alert.
   - Subsequent scans within the same session respect cooldown and prevent duplicate rows.
5. If an unregistered person appears, the system shows **"Student Not Recognized. Please Register First."** and does not mark attendance.

---

## 8. Database Schema Explanation

1. **`admin`**: Stores `id`, `username`, `password_hash` (salted cryptographic hash), and `created_at`.
2. **`students`**: Stores `id`, `name`, `enrollment_number` (unique), `branch`, `semester`, `section`, `email`, `consent_given`, `consent_timestamp`, `is_demo`, and `created_at`.
3. **`attendance`**: Stores `id`, `student_id` (FK to `students` with `ON DELETE CASCADE`), `date`, `time`, `status`, `session_id`, `confidence`, and enforces `UNIQUE (student_id, date, session_id)` to guarantee zero duplicates.
4. **`face_data`**: Stores `id`, `student_id` (unique FK with `ON DELETE CASCADE`), `biometric_model_data` (algorithm metadata & sample hashes), `dataset_dir`, `sample_count`, `model_label`, and `updated_at`.
5. **`settings`**: Persists configurable `confidence_threshold`, `cooldown_seconds`, and `default_session` across server restarts.

---

## 9. Limitations & Future Scope

### Current Limitations
- **LBPH Sensitivity:** OpenCV LBPH performs best under consistent frontal lighting; extreme side angles or very dim lighting may raise LBPH distance above the threshold.
- **Liveness Detection:** Basic Haar + LBPH does not include anti-spoofing (3D depth or blink challenge) against high-resolution photos held up to the camera.
- **Single-Node SQLite:** Ideal for college mini-projects and departmental deployments; high-concurrency campus-wide traffic would benefit from PostgreSQL.

### Future Scope
- Integrate deep-learning embeddings (e.g., FaceNet / ArcFace / MediaPipe) for pose- and lighting-invariant accuracy.
- Add eye-blink / head-movement liveness detection to prevent photo spoofing.
- Automated email/SMS absence alerts to students and faculty advisors.
- Multi-camera classroom IP stream support and role-based faculty logins.
