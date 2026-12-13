/* FACEATTEND AI - Shared Frontend Utilities */

window.FaceAttend = (() => {
    function getCsrfToken() {
        const meta = document.querySelector('meta[name="csrf-token"]');
        return meta ? meta.getAttribute("content") : "";
    }

    async function apiFetch(url, options = {}) {
        const headers = new Headers(options.headers || {});
        if (!headers.has("X-CSRF-Token")) {
            headers.set("X-CSRF-Token", getCsrfToken());
        }
        if (options.body && typeof options.body === "object" && !(options.body instanceof FormData)) {
            if (!headers.has("Content-Type")) {
                headers.set("Content-Type", "application/json");
            }
            options.body = JSON.stringify(options.body);
        }
        const resp = await fetch(url, { ...options, headers });
        const contentType = resp.headers.get("content-type") || "";
        const data = contentType.includes("application/json") ? await resp.json() : null;
        if (!resp.ok) {
            const msg = (data && (data.error || data.message)) || `Request failed (${resp.status})`;
            const err = new Error(msg);
            err.status = resp.status;
            err.data = data;
            throw err;
        }
        return data;
    }

    function showToast(message, type = "info") {
        const container = document.getElementById("toastStack");
        if (!container) return;

        const colorMap = {
            success: { bg: "text-bg-success", icon: "bi-check-circle-fill" },
            danger: { bg: "text-bg-danger", icon: "bi-exclamation-octagon-fill" },
            warning: { bg: "text-bg-warning", icon: "bi-exclamation-triangle-fill" },
            info: { bg: "text-bg-primary", icon: "bi-info-circle-fill" },
        };
        const style = colorMap[type] || colorMap.info;

        const toastEl = document.createElement("div");
        toastEl.className = `toast align-items-center ${style.bg} border-0 shadow-lg show`;
        toastEl.setAttribute("role", "alert");

        const flex = document.createElement("div");
        flex.className = "d-flex align-items-center px-3 py-2";

        const iconEl = document.createElement("i");
        iconEl.className = `bi ${style.icon} me-2 fs-5`;

        const bodyEl = document.createElement("div");
        bodyEl.className = "toast-body px-0 py-1 fw-medium";
        bodyEl.textContent = message;

        const closeBtn = document.createElement("button");
        closeBtn.type = "button";
        closeBtn.className = "btn-close btn-close-white ms-auto ps-2";
        closeBtn.addEventListener("click", () => toastEl.remove());

        flex.append(iconEl, bodyEl, closeBtn);
        toastEl.appendChild(flex);
        container.appendChild(toastEl);

        setTimeout(() => {
            toastEl.classList.remove("show");
            setTimeout(() => toastEl.remove(), 250);
        }, 4500);
    }

    function describeCameraError(err) {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            return "Camera access is unavailable in this browser context. Please use HTTPS or localhost in a modern browser.";
        }
        const name = (err && err.name) || "";
        if (name === "NotAllowedError" || name === "PermissionDeniedError") {
            return "Webcam permission was denied. Please allow camera access in your browser address bar and try again.";
        }
        if (name === "NotFoundError" || name === "DevicesNotFoundError") {
            return "No webcam device was detected. Please connect a camera and retry.";
        }
        if (name === "NotReadableError" || name === "TrackStartError") {
            return "The webcam is currently in use by another application. Close other apps using the camera and retry.";
        }
        return (err && err.message) || "Unable to access webcam. Please check camera permissions and hardware.";
    }

    async function openStudentHistoryModal(studentId) {
        const modalEl = document.getElementById("studentHistoryModal");
        if (!modalEl) return;
        const modal = bootstrap.Modal.getOrCreateInstance(modalEl);

        const titleEl = document.getElementById("historyModalTitle");
        const metaEl = document.getElementById("historyModalMeta");
        const tbody = document.getElementById("historyModalBody");

        titleEl.textContent = "Loading student history...";
        metaEl.textContent = "";
        tbody.innerHTML = '<tr><td colspan="5" class="text-center py-4 text-muted">Loading...</td></tr>';
        modal.show();

        try {
            const data = await apiFetch(`/api/student/${studentId}/history`);
            const s = data.student;
            titleEl.textContent = `${s.name} (${s.enrollment_number})`;
            metaEl.textContent = `${s.branch} • Sem ${s.semester} • Sec ${s.section} • Days Present: ${data.days_present} (${data.total_records} records)`;

            if (!data.records.length) {
                tbody.innerHTML = '<tr><td colspan="5" class="text-center py-4 text-muted">No attendance records found for this student yet.</td></tr>';
                return;
            }

            tbody.innerHTML = "";
            data.records.forEach((rec) => {
                const tr = document.createElement("tr");

                const tdDate = document.createElement("td");
                tdDate.textContent = rec.date;

                const tdTime = document.createElement("td");
                tdTime.textContent = rec.time;

                const tdSession = document.createElement("td");
                tdSession.textContent = rec.session_id;

                const tdConf = document.createElement("td");
                tdConf.textContent = rec.confidence !== null && rec.confidence !== undefined ? `${rec.confidence}%` : "Manual/Demo";

                const tdStatus = document.createElement("td");
                const badge = document.createElement("span");
                badge.className = "badge badge-soft-success rounded-pill px-3";
                badge.textContent = rec.status;
                tdStatus.appendChild(badge);

                tr.append(tdDate, tdTime, tdSession, tdConf, tdStatus);
                tbody.appendChild(tr);
            });
        } catch (err) {
            tbody.innerHTML = "";
            const tr = document.createElement("tr");
            const td = document.createElement("td");
            td.colSpan = 5;
            td.className = "text-center py-4 text-danger";
            td.textContent = err.message;
            tr.appendChild(td);
            tbody.appendChild(tr);
        }
    }

    function initCommonUI() {
        const sidebar = document.getElementById("appSidebar");
        const backdrop = document.getElementById("sidebarBackdrop");
        const toggleBtn = document.getElementById("sidebarToggleBtn");

        if (toggleBtn && sidebar && backdrop) {
            const closeMenu = () => {
                sidebar.classList.remove("open");
                backdrop.classList.remove("show");
            };
            toggleBtn.addEventListener("click", () => {
                sidebar.classList.toggle("open");
                backdrop.classList.toggle("show");
            });
            backdrop.addEventListener("click", closeMenu);
        }

        const clockEl = document.getElementById("liveHeaderClock");
        if (clockEl) {
            const updateClock = () => {
                const now = new Date();
                clockEl.textContent = now.toLocaleString(undefined, {
                    weekday: "short",
                    year: "numeric",
                    month: "short",
                    day: "2-digit",
                    hour: "2-digit",
                    minute: "2-digit",
                    second: "2-digit",
                });
            };
            updateClock();
            setInterval(updateClock, 1000);
        }
    }

    document.addEventListener("DOMContentLoaded", initCommonUI);

    return {
        getCsrfToken,
        apiFetch,
        showToast,
        describeCameraError,
        openStudentHistoryModal,
    };
})();
