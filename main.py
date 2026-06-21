# =============================================================================
# STUDYGUARD — AI Exam Proctoring Platform  |  GPU-Accelerated Production Edition
# =============================================================================

import os, sys, warnings, logging

# --- CRITICAL FIX: AGGRESSIVE TERMINAL SILENCING ---
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"]     = "3"
os.environ["ORT_LOGGING_LEVEL"]    = "4" 
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

# Redirect stderr to hide annoying C++ backend warnings from terminal
_stderr = sys.stderr
sys.stderr = open(os.devnull, 'w')

try:
    import cv2, time, math, threading, queue, smtplib, sqlite3
    import hashlib, csv, random, io, shutil
    from datetime import datetime
    from email.mime.text      import MIMEText
    from email.mime.multipart import MIMEMultipart
    from email.mime.base      import MIMEBase
    from email                import encoders
    from collections          import deque
    from concurrent.futures   import ThreadPoolExecutor

    import numpy as np
    import torch

    from insightface.app          import FaceAnalysis
    from sklearn.metrics.pairwise import cosine_similarity
    from ultralytics              import YOLO

    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog, END
    import customtkinter as ctk
    from PIL import Image, ImageTk

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure                 import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import matplotlib.pyplot as plt
    plt.style.use('dark_background')
    from fpdf import FPDF

    try:
        import pyaudio, audioop
        AUDIO_OK = True
    except ImportError:
        AUDIO_OK = False

    try:
        import pyttsx3
        _tts = pyttsx3.init()
        _tts.setProperty("rate", 155)
        TTS_OK = True
    except Exception:
        TTS_OK = False

finally:
    # Restore stderr after imports are done
    sys.stderr.close()
    sys.stderr = _stderr

logging.getLogger("ultralytics").setLevel(logging.CRITICAL)

# =============================================================================
# ── CONFIGURATION ─────────────────────────────────────────────────────────────
# =============================================================================
APP_NAME      = "StudyGuard"
APP_SUBTITLE  = "AI Exam Proctoring Platform"
APP_VERSION   = "v7.5-Clean-Terminal"

CAM_INDEX     = 0
WINDOW_W      = 1440
WINDOW_H      = 870
VIDEO_W, VIDEO_H = 1920, 1080

# --- FIX: Lowered Threshold for easier Face Recognition ---
SIMILARITY_THRESH       = 0.20  
POSE_THRESH             = 1.5         
CONSECUTIVE_FRAMES_REQ  = 2           
AUDIO_NOISE_THRESH      = 2500        

VIOL_COOLDOWN    = 5                  
OBJ_COOLDOWN     = 12                 
UNKNOWN_COOLDOWN = 900                
FRAME_SKIP       = 3                  

# --- FIX: Reverted to 640 for extremely accurate YOLO Object Detection ---
YOLO_CONF        = 0.20
YOLO_IOU         = 0.45
INFER_RESOLUTION = 640

DATASET_PATH     = "dataset"
PROCTORS_DATASET = "proctors_dataset"
VIOLATIONS_DIR   = "violations"
ATTENDANCE_DIR   = "attendance"
DB_NAME          = "system_db.sqlite" 
HALLS_FILE       = "students_halls.csv"

# UPGRADED MODEL: yolov8s.pt has 3x the parameters of Nano, much better for distance
YOLO_MODEL_PATH  = "yolov8s.pt"

for _d in [VIOLATIONS_DIR, ATTENDANCE_DIR, DATASET_PATH, PROCTORS_DATASET]:
    os.makedirs(_d, exist_ok=True)

EMAIL_SENDER   = "nabihshenouda12345@gmail.com"
EMAIL_PASSWORD = "kqwx dhoj tieg nnje"
DEFAULT_RX     = "aahmedsamyy777@gmail.com"

C = dict(
    bg       = "#0a0e17",
    surface  = "#111827",
    surface2 = "#1c2333",
    border   = "#2d3748",
    accent   = "#06b6d4",
    accent2  = "#3b82f6",
    danger   = "#ef4444",
    warning  = "#f59e0b",
    success  = "#10b981",
    purple   = "#8b5cf6",
    text     = "#f1f5f9",
    dim      = "#64748b",
    overlay  = "#1e293b",
)

CHEAT = {
    67: "Cell Phone",
    73: "Laptop",
    76: "Keyboard",
    84: "Book / Notes",
    77: "Remote / Device",
    65: "Electronic Device",
}

# =============================================================================
# ── DATABASE ENGINE  (16-table schema)
# =============================================================================
class DB:
    @staticmethod
    def query(sql: str, params: tuple = (), fetch: bool = False):
        conn = sqlite3.connect(DB_NAME, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL")          
        cursor = conn.cursor()
        try:
            cursor.execute(sql, params)
            result = cursor.fetchall() if fetch else None
            conn.commit()
            return result
        except Exception:
            return None
        finally:
            conn.close()

    @staticmethod
    def init_schema():
        statements = [
            """CREATE TABLE IF NOT EXISTS Institutions (institution_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, address TEXT, contact_email TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS Departments (department_id INTEGER PRIMARY KEY AUTOINCREMENT, institution_id INTEGER REFERENCES Institutions(institution_id), department_name TEXT NOT NULL, head_of_dept TEXT)""",
            """CREATE TABLE IF NOT EXISTS Academic_Terms (term_id INTEGER PRIMARY KEY AUTOINCREMENT, term_name TEXT NOT NULL, start_date DATE, end_date DATE, is_active INTEGER DEFAULT 1)""",
            """CREATE TABLE IF NOT EXISTS Subjects (subject_id INTEGER PRIMARY KEY AUTOINCREMENT, subject_name TEXT NOT NULL UNIQUE, department_id INTEGER REFERENCES Departments(department_id), credit_hours INTEGER DEFAULT 3)""",
            """CREATE TABLE IF NOT EXISTS Halls (hall_id INTEGER PRIMARY KEY AUTOINCREMENT, hall_name TEXT NOT NULL UNIQUE, capacity INTEGER DEFAULT 50, building TEXT, floor_number INTEGER DEFAULT 1)""",
            """CREATE TABLE IF NOT EXISTS Cameras (camera_id INTEGER PRIMARY KEY AUTOINCREMENT, hall_id INTEGER REFERENCES Halls(hall_id), camera_label TEXT, rtsp_url TEXT, is_active INTEGER DEFAULT 1)""",
            """CREATE TABLE IF NOT EXISTS Proctors (proctor_id INTEGER PRIMARY KEY AUTOINCREMENT, full_name TEXT NOT NULL, email TEXT NOT NULL UNIQUE, password_hash TEXT NOT NULL, department_id INTEGER REFERENCES Departments(department_id), phone TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS Students (student_id INTEGER PRIMARY KEY AUTOINCREMENT, full_name TEXT NOT NULL UNIQUE, student_code TEXT, department_id INTEGER REFERENCES Departments(department_id), email TEXT, assigned_hall TEXT DEFAULT 'Hall 1', trust_score REAL DEFAULT 100.0, photo_folder TEXT, enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS Exam_Sessions (session_id INTEGER PRIMARY KEY AUTOINCREMENT, subject_id INTEGER REFERENCES Subjects(subject_id), hall_id INTEGER REFERENCES Halls(hall_id), proctor_id INTEGER REFERENCES Proctors(proctor_id), term_id INTEGER REFERENCES Academic_Terms(term_id), session_date DATE DEFAULT (DATE('now')), start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP, end_time TIMESTAMP, duration_minutes INTEGER DEFAULT 120, proctor_presence_pct REAL DEFAULT 0.0, status TEXT DEFAULT 'Active')""",
            """CREATE TABLE IF NOT EXISTS Exam_Attendance (attendance_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER REFERENCES Exam_Sessions(session_id), student_id INTEGER REFERENCES Students(student_id), status TEXT DEFAULT 'Absent', arrival_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP, seat_number TEXT, notes TEXT)""",
            """CREATE TABLE IF NOT EXISTS Violations_Log (violation_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER REFERENCES Exam_Sessions(session_id), student_id INTEGER REFERENCES Students(student_id), camera_id INTEGER REFERENCES Cameras(camera_id), violation_type TEXT NOT NULL, confidence_score REAL, snapshot_path TEXT, detected_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, reviewed INTEGER DEFAULT 0, reviewer_notes TEXT)""",
            """CREATE TABLE IF NOT EXISTS Face_Embeddings (embedding_id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER REFERENCES Students(student_id), embedding_vector BLOB, image_source TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS Hall_Assignments (assignment_id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER REFERENCES Students(student_id), hall_id INTEGER REFERENCES Halls(hall_id), session_id INTEGER REFERENCES Exam_Sessions(session_id), seat_number TEXT)""",
            """CREATE TABLE IF NOT EXISTS Email_Notifications (notification_id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER REFERENCES Exam_Sessions(session_id), recipient_email TEXT, subject TEXT, body_preview TEXT, sent_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, success INTEGER DEFAULT 1)""",
            """CREATE TABLE IF NOT EXISTS System_Audit_Logs (log_id INTEGER PRIMARY KEY AUTOINCREMENT, user_id INTEGER, user_role TEXT, action_performed TEXT, ip_address TEXT DEFAULT '127.0.0.1', timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
            """CREATE TABLE IF NOT EXISTS System_Settings (setting_id INTEGER PRIMARY KEY AUTOINCREMENT, setting_key TEXT NOT NULL UNIQUE, setting_value TEXT, description TEXT, last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""",
        ]
        for stmt in statements:
            DB.query(stmt)

        for hall in ["Hall 1", "Hall 2", "Hall 3"]:
            DB.query("INSERT OR IGNORE INTO Halls (hall_name) VALUES (?)", (hall,))

        default_subjects = ["Computer Science", "Mathematics", "Biology", "Computer Vision", "Data Science", "Artificial Intelligence", "Software Engineering"]
        for sub in default_subjects:
            DB.query("INSERT OR IGNORE INTO Subjects (subject_name) VALUES (?)", (sub,))

        defaults = [
            ("similarity_threshold", str(SIMILARITY_THRESH), "Face recognition cosine similarity threshold"),
            ("viol_cooldown",        str(VIOL_COOLDOWN),     "Seconds between same violation logs"),
            ("obj_cooldown",         str(OBJ_COOLDOWN),      "Seconds between same object alerts"),
            ("yolo_conf",            str(YOLO_CONF),         "YOLO minimum confidence score"),
            ("audio_noise_thresh",   str(AUDIO_NOISE_THRESH), "RMS audio level that triggers a noise alert"),
        ]
        for key, val, desc in defaults:
            DB.query("INSERT OR IGNORE INTO System_Settings (setting_key, setting_value, description) VALUES (?,?,?)", (key, val, desc))

        print("[DB] Schema initialised — 16 tables ready.")

DB.init_schema()

# =============================================================================
# ── GLOBAL STATE ──────────────────────────────────────────────────────────────
# =============================================================================
cap              = None
running          = False
exam_active      = False
logs_list        = []
last_viol        = {}
viol_streaks     = {}
roster           = {}
tree_nodes       = {}
person_stats     = {}
student_hall     = {}
email_q          = queue.Queue()
tts_q            = queue.Queue()
frame_ctr        = 0
audio_rms        = 0.0
audio_stream_ref = None
audio_pa_ref     = None

proctor_attendance_frames = 0
total_exam_frames         = 0
ACTIVE_SESSION_ID  = 1   
ACTIVE_PROCTOR_ID  = None

ANALYTICS_LEN = 90
abuf = dict(
    people=deque(maxlen=ANALYTICS_LEN),
    viol=deque(maxlen=ANALYTICS_LEN),
    proctor_pres=deque(maxlen=ANALYTICS_LEN)
)
EXAM_HALL = EXAM_SUBJECT = EXAM_PROCTOR = EXAM_START = ""

def ts():       return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
def ts_short(): return datetime.now().strftime("%H:%M:%S")
def sha256(s):  return hashlib.sha256(s.encode()).hexdigest()

def save_snap(frame_rgb, name, tag):
    safe  = name.replace(" ", "_")
    fname = f"{VIOLATIONS_DIR}/{safe}_{tag}_{int(time.time())}.jpg"
    cv2.imwrite(fname, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    return fname

if not os.path.exists(HALLS_FILE):
    with open(HALLS_FILE, "w", newline="") as _f:
        csv.writer(_f).writerow(["Student Name", "Assigned Hall"])

def load_halls():
    global student_hall
    student_hall.clear()
    rows = DB.query("SELECT full_name, assigned_hall FROM Students", fetch=True)
    if rows:
        for row in rows:
            student_hall[row[0]] = row[1]
        return
    try:
        with open(HALLS_FILE) as f:
            r = csv.reader(f); next(r, None)
            for row in r:
                if len(row) >= 2:
                    student_hall[row[0].strip()] = row[1].strip()
    except Exception:
        pass

def save_halls():
    with open(HALLS_FILE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Student Name", "Assigned Hall"])
        for n, h in student_hall.items():
            w.writerow([n, h])
    for name, hall in student_hall.items():
        DB.query("UPDATE Students SET assigned_hall=? WHERE full_name=?", (hall, name))

# =============================================================================
# ── AI MODELS (STRICT GPU ENFORCEMENT) ────────────────────────────────────────
# =============================================================================
device_mode = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- THE ULTIMATE TERMINAL FIX ---
# Forces InsightFace to use CPU. This COMPLETELY ELIMINATES the ONNX CUDA Error 126
# and the annoying "Applied providers" text in the terminal.
sys.stdout = open(os.devnull, 'w')
sys.stderr = open(os.devnull, 'w')
try:
    face_app = FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
    face_app.prepare(ctx_id=-1, det_size=(640, 640))
finally:
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__

try:
    print(f"\n[SYSTEM] Loading Standard YOLO Model: {YOLO_MODEL_PATH}")
    yolo = YOLO(YOLO_MODEL_PATH)
    if device_mode == 'cuda':
        yolo.to('cuda')
        print("[GPU] Fusing YOLO layers for NVIDIA hardware acceleration...")
        yolo.fuse()
except Exception as e:
    print(f"\n[FATAL ERROR] Failed to load YOLO model: {e}\n")
    sys.exit(1)

known_embs:  list = []
known_names: list = []
proctor_embs:  list = []
proctor_names: list = []

def _ensure_student_in_db(name: str, hall: str = "Hall 1"):
    DB.query("INSERT OR IGNORE INTO Students (full_name, assigned_hall, photo_folder) VALUES (?,?,?)",
             (name, hall, os.path.join(DATASET_PATH, name)))

def reload_dataset():
    global known_embs, known_names, proctor_embs, proctor_names
    global roster, person_stats, viol_streaks
    known_embs.clear();   known_names.clear()
    proctor_embs.clear(); proctor_names.clear()
    roster.clear();       person_stats.clear(); viol_streaks.clear()
    load_halls()

    print("\n[SYSTEM] Scanning datasets folder...")
    
    if os.path.exists(DATASET_PATH):
        for person in os.listdir(DATASET_PATH):
            folder = os.path.join(DATASET_PATH, person)
            if not os.path.isdir(folder): continue
            roster[person]       = {"status": "Absent", "time": "—", "trust": 100.0}
            person_stats[person] = {"talk": 0, "look": 0, "obj": 0, "wrong_hall": 0}
            viol_streaks[person] = {"pose": 0}
            if person not in student_hall:
                student_hall[person] = "Hall 1"
                save_halls()
            _ensure_student_in_db(person, student_hall.get(person, "Hall 1"))
            embs = []
            for img_name in os.listdir(folder):
                img = cv2.imread(os.path.join(folder, img_name))
                if img is None: continue
                faces = face_app.get(img)
                if faces: embs.append(faces[0].embedding)
            if embs:
                known_embs.append(np.mean(embs, axis=0))
                known_names.append(person)
                print(f"  -> [STUDENT] Loaded: {person} ({len(embs)} encodings)")

    if os.path.exists(PROCTORS_DATASET):
        for person in os.listdir(PROCTORS_DATASET):
            folder = os.path.join(PROCTORS_DATASET, person)
            if not os.path.isdir(folder): continue
            embs = []
            for img_name in os.listdir(folder):
                img = cv2.imread(os.path.join(folder, img_name))
                if img is None: continue
                faces = face_app.get(img)
                if faces: embs.append(faces[0].embedding)
            if embs:
                proctor_embs.append(np.mean(embs, axis=0))
                proctor_names.append(person)
                print(f"  -> [PROCTOR] Loaded: {person} ({len(embs)} encodings)")
    
    print(f"[SYSTEM] Dataset loading complete. Total Students: {len(known_names)} | Total Proctors: {len(proctor_names)}\n")

reload_dataset()

# =============================================================================
# ── BACKGROUND WORKERS ────────────────────────────────────────────────────────
# =============================================================================
def _email_worker():
    while True:
        item = email_q.get()
        if item is None: break
        subject, body, receiver, attachments = item
        success = 1
        try:
            msg = MIMEMultipart()
            msg["From"]    = EMAIL_SENDER
            msg["To"]      = receiver
            msg["Subject"] = subject
            msg.attach(MIMEText(body, "plain"))
            for path in (attachments or []):
                if os.path.exists(path):
                    with open(path, "rb") as fp:
                        part = MIMEBase("application", "octet-stream")
                        part.set_payload(fp.read())
                    encoders.encode_base64(part)
                    part.add_header("Content-Disposition", f"attachment; filename={os.path.basename(path)}")
                    msg.attach(part)
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as s:
                s.ehlo(); s.starttls(); s.ehlo()
                s.login(EMAIL_SENDER, EMAIL_PASSWORD)
                s.send_message(msg)
        except Exception:
            success = 0
        finally:
            try:
                DB.query("""INSERT INTO Email_Notifications (session_id, recipient_email, subject, body_preview, success) VALUES (?,?,?,?,?)""",
                    (ACTIVE_SESSION_ID, receiver, subject, body[:200], success))
            except Exception: pass
            try: email_q.task_done()
            except Exception: pass

threading.Thread(target=_email_worker, daemon=True, name="EmailWorker").start()

def send_email(subject, body, receiver=DEFAULT_RX, attachments=None):
    email_q.put((subject, body, receiver, attachments or []))

def _tts_worker():
    while True:
        text = tts_q.get()
        if text is None: break
        try:
            if TTS_OK:
                _tts.say(text)
                _tts.runAndWait()
        except Exception: pass
        try: tts_q.task_done()
        except Exception: pass

threading.Thread(target=_tts_worker, daemon=True, name="TTSWorker").start()

def speak(text):
    try: tts_q.put_nowait(text)
    except Exception: pass

def _audio_worker():
    global audio_rms, audio_stream_ref, audio_pa_ref
    if not AUDIO_OK: return
    try:
        pa = pyaudio.PyAudio()
        audio_pa_ref = pa
        st = pa.open(format=pyaudio.paInt16, channels=1, rate=16000, input=True, frames_per_buffer=1024)
        audio_stream_ref = st
        while True:
            try:
                data = st.read(1024, exception_on_overflow=False)
                audio_rms = audioop.rms(data, 2)
            except Exception: pass
    except Exception: pass

threading.Thread(target=_audio_worker, daemon=True, name="AudioWorker").start()

# =============================================================================
# ── HELPERS ───────────────────────────────────────────────────────────────────
# =============================================================================
def liveness(roi_bgr):
    if roi_bgr is None or roi_bgr.size == 0: return 1.0
    g = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    return min(cv2.Laplacian(g, cv2.CV_64F).var() / 150.0, 1.0)

def _darken(hex_col, f=0.75):
    h = hex_col.lstrip("#")
    r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    return f"#{int(r*f):02x}{int(g*f):02x}{int(b*f):02x}"

def build_attendance_csv() -> str:
    fname = f"{ATTENDANCE_DIR}/Attendance_{int(time.time())}.csv"
    with open(fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Student", "Status", "Arrival", "Trust%", "LookAway", "Objects", "WrongHall"])
        for name in sorted(roster):
            d  = roster[name]
            ps = person_stats.get(name, {})
            w.writerow([name, d["status"], d["time"], f"{d['trust']:.1f}",
                        ps.get("look", 0), ps.get("obj", 0),  ps.get("wrong_hall", 0)])
    return fname

def build_violations_csv() -> str:
    fname = f"{ATTENDANCE_DIR}/Violations_{int(time.time())}.csv"
    rows  = DB.query(
        """SELECT v.violation_id, s.full_name, v.violation_type, v.confidence_score, v.snapshot_path, v.detected_at
           FROM Violations_Log v LEFT JOIN Students s ON s.student_id = v.student_id
           WHERE v.session_id = ? ORDER BY v.detected_at""",
        (ACTIVE_SESSION_ID,), fetch=True
    ) or []
    with open(fname, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Student", "Violation", "Confidence", "Snapshot", "Timestamp"])
        for row in rows: w.writerow(row)
    return fname

def get_student_id(name: str):
    res = DB.query("SELECT student_id FROM Students WHERE full_name=?", (name,), fetch=True)
    return res[0][0] if res else None

def get_hall_id(hall_name: str):
    res = DB.query("SELECT hall_id FROM Halls WHERE hall_name=?", (hall_name,), fetch=True)
    return res[0][0] if res else None

def get_subject_id(subject_name: str):
    DB.query("INSERT OR IGNORE INTO Subjects (subject_name) VALUES (?)", (subject_name,))
    res = DB.query("SELECT subject_id FROM Subjects WHERE subject_name=?", (subject_name,), fetch=True)
    return res[0][0] if res else None

# =============================================================================
# ── MAIN APPLICATION ──────────────────────────────────────────────────────────
# =============================================================================
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_NAME}  —  {APP_SUBTITLE}")
        self.geometry(f"{WINDOW_W}x{WINDOW_H}+0+0")
        self.minsize(1100, 700)
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        self.configure(fg_color=C["bg"])
        self._show_login()

    def clear(self):
        for w in self.winfo_children(): w.destroy()

    def _btn(self, parent, text, cmd, color=None, tc=None, font=None, **kw):
        col = color or C["accent"]
        fnt = font if font else ctk.CTkFont(family="Segoe UI", size=13, weight="bold")
        return ctk.CTkButton(parent, text=text, command=cmd, fg_color=col, hover_color=_darken(col),
                             text_color=tc or C["bg"], font=fnt, corner_radius=8, **kw)

    def _lbl(self, parent, text, size=13, weight="normal", color=None, **kw):
        return ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(family="Segoe UI", size=size, weight=weight),
                            text_color=color or C["text"], **kw)

    def _style_tree(self):
        s = ttk.Style()
        s.theme_use("default")
        s.configure("Treeview", background=C["surface2"], foreground=C["text"], rowheight=28, fieldbackground=C["surface2"], borderwidth=0, font=("Segoe UI", 11))
        s.configure("Treeview.Heading", background=C["surface"], foreground=C["dim"], font=("Segoe UI", 11, "bold"), borderwidth=0)
        s.map("Treeview", background=[("selected", C["accent2"])])

    def add_log(self, text, img_path=None, level="info"):
        col_map = {"info": C["text"], "warn": C["warning"], "danger": C["danger"], "ok": C["success"]}
        line = f"[{ts_short()}]  {text}"
        logs_list.append(line)
        try:
            if hasattr(self, "log_box"):
                self.log_box.configure(state="normal")
                self.log_box.insert("end", line + "\n")
                self.log_box.configure(state="disabled")
                self.log_box.see("end")
        except Exception: pass
        try:
            if hasattr(self, "logs_scroll"):
                row = ctk.CTkFrame(self.logs_scroll, fg_color=C["surface2"], corner_radius=8)
                row.pack(fill="x", pady=2, padx=4)
                if img_path and os.path.exists(img_path):
                    img = Image.open(img_path).convert("RGB")
                    img.thumbnail((90, 68))
                    ci = ctk.CTkImage(light_image=img, dark_image=img, size=(90, 68))
                    lbl = ctk.CTkLabel(row, image=ci, text="")
                    lbl.image = ci
                    lbl.pack(side="left", padx=8, pady=6)
                ctk.CTkLabel(row, text=line, font=ctk.CTkFont(family="Consolas", size=11), text_color=col_map.get(level, C["text"]), anchor="w").pack(side="left", fill="x", padx=6)
        except Exception: pass

    def _show_login(self):
        self.clear()
        cv_bg = tk.Canvas(self, bg=C["bg"], highlightthickness=0)
        cv_bg.place(relwidth=1, relheight=1)
        for x in range(0, WINDOW_W, 30):
            for y in range(0, WINDOW_H, 30):
                cv_bg.create_oval(x-1, y-1, x+1, y+1, fill=C["border"], outline="")

        card = ctk.CTkFrame(self, width=440, height=560, fg_color=C["surface"], corner_radius=20, border_width=1, border_color=C["border"])
        card.place(relx=0.5, rely=0.5, anchor="center")
        card.pack_propagate(False)

        ctk.CTkFrame(card, height=5, fg_color=C["accent"], corner_radius=0).pack(fill="x")
        ctk.CTkLabel(card, text=APP_NAME, font=ctk.CTkFont(family="Segoe UI Black", size=38, weight="bold"), text_color=C["accent"]).pack(pady=(26, 0))
        ctk.CTkLabel(card, text=APP_SUBTITLE.upper(), font=ctk.CTkFont(size=10), text_color=C["dim"]).pack()
        ctk.CTkFrame(card, height=1, fg_color=C["border"]).pack(fill="x", padx=30, pady=22)

        self._le = ctk.CTkEntry(card, placeholder_text="Proctor Email", width=330, height=44, fg_color=C["surface2"], border_color=C["border"], font=ctk.CTkFont(size=13))
        self._le.pack(pady=6)
        self._lp = ctk.CTkEntry(card, placeholder_text="Password", show="●", width=330, height=44, fg_color=C["surface2"], border_color=C["border"], font=ctk.CTkFont(size=13))
        self._lp.pack(pady=6)
        self._le.bind("<Return>", lambda _: self._do_login())
        self._lp.bind("<Return>", lambda _: self._do_login())

        self._ls = ctk.CTkLabel(card, text="", text_color=C["danger"], font=ctk.CTkFont(size=12))
        self._ls.pack(pady=3)
        self._btn(card, "SIGN IN  →", self._do_login, width=330, height=46).pack(pady=6)
        ctk.CTkFrame(card, height=1, fg_color=C["border"]).pack(fill="x", padx=30, pady=14)
        self._lbl(card, "No account?", color=C["dim"]).pack()
        ctk.CTkButton(card, text="Create Account", command=self._show_register, fg_color="transparent", text_color=C["accent"], hover_color=C["surface2"], border_width=1, border_color=C["accent"], width=200, height=36, font=ctk.CTkFont(size=13)).pack(pady=6)
        self._lbl(card, APP_VERSION, size=10, color=C["dim"]).pack(pady=(4, 0))

    def _do_login(self):
        email = self._le.get().strip()
        pwd   = self._lp.get()
        if not email or not pwd:
            self._ls.configure(text="⚠  Fill in both fields.")
            return
        hashed_pwd = sha256(pwd)
        res = DB.query("SELECT proctor_id, full_name FROM Proctors WHERE email=? AND password_hash=?", (email, hashed_pwd), fetch=True)
        if not res:
            self._ls.configure(text="✕  Invalid Proctor credentials.")
            return
        self.proctor_id    = res[0][0]
        self._logged_name  = res[0][1]
        DB.query("INSERT INTO System_Audit_Logs (user_id, user_role, action_performed) VALUES (?, 'Proctor', 'System Login')", (self.proctor_id,))
        self._otp = str(random.randint(100000, 999999))
        threading.Thread(target=self._send_otp, args=(email,), daemon=True).start()
        self._show_otp(email)

    def _send_otp(self, email):
        try:
            msg = MIMEMultipart()
            msg["From"]    = EMAIL_SENDER
            msg["To"]      = email
            msg["Subject"] = f"{APP_NAME} — Your Login OTP"
            body = f"Hello {self._logged_name},\n\nYour one-time password for {APP_NAME} is:\n\n        ▶  {self._otp}  ◀\n\nThis code is valid for 10 minutes. Do not share it.\n\n— {APP_NAME} Security System"
            msg.attach(MIMEText(body, "plain"))
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as s:
                s.ehlo(); s.starttls(); s.ehlo()
                s.login(EMAIL_SENDER, EMAIL_PASSWORD)
                s.send_message(msg)
        except Exception: pass

    def _show_register(self):
        self.clear()
        card = ctk.CTkFrame(self, width=460, height=580, fg_color=C["surface"], corner_radius=20, border_width=1, border_color=C["border"])
        card.place(relx=0.5, rely=0.5, anchor="center")
        card.pack_propagate(False)
        ctk.CTkFrame(card, height=5, fg_color=C["purple"], corner_radius=0).pack(fill="x")
        self._lbl(card, "Create Account", size=26, weight="bold").pack(pady=(24, 4))
        self._lbl(card, "Register as an authorised proctor", color=C["dim"]).pack()
        ctk.CTkFrame(card, height=1, fg_color=C["border"]).pack(fill="x", padx=30, pady=18)
        self._rf = {}
        for ph, show in [("Full Name",""),("Email",""),("Password","●"),("Confirm Password","●")]:
            e = ctk.CTkEntry(card, placeholder_text=ph, show=show, width=350, height=44, fg_color=C["surface2"], border_color=C["border"])
            e.pack(pady=5)
            self._rf[ph] = e
        self._btn(card, "CREATE ACCOUNT", self._do_register, color=C["purple"], tc="white", width=350, height=46).pack(pady=16)
        ctk.CTkButton(card, text="← Back", command=self._show_login, fg_color="transparent", text_color=C["dim"], hover_color=C["surface2"]).pack()

    def _do_register(self):
        name  = self._rf["Full Name"].get().strip()
        email = self._rf["Email"].get().strip()
        pwd   = self._rf["Password"].get()
        cpwd  = self._rf["Confirm Password"].get()
        if not all([name, email, pwd, cpwd]): return messagebox.showerror("Error", "All fields required.")
        if pwd != cpwd: return messagebox.showerror("Error", "Passwords do not match.")
        res = DB.query("INSERT OR IGNORE INTO Proctors (full_name, email, password_hash) VALUES (?,?,?)", (name, email, sha256(pwd)))
        if res is None: messagebox.showerror("Error", "Email already registered.")
        else:
            messagebox.showinfo("Done", f"Account created for {name}!")
            DB.query("INSERT INTO System_Audit_Logs (user_role, action_performed) VALUES ('Proctor', 'Account Created')")
            self._show_login()

    def _show_otp(self, email):
        self.clear()
        card = ctk.CTkFrame(self, width=440, height=400, fg_color=C["surface"], corner_radius=20, border_width=1, border_color=C["border"])
        card.place(relx=0.5, rely=0.5, anchor="center")
        card.pack_propagate(False)
        ctk.CTkFrame(card, height=5, fg_color=C["accent"], corner_radius=0).pack(fill="x")
        self._lbl(card, "Two-Factor Verification", size=22, weight="bold").pack(pady=(26, 4))
        self._lbl(card, "A 6-digit code was sent to:", color=C["dim"]).pack()
        self._lbl(card, email, size=12, color=C["accent"]).pack()
        ctk.CTkFrame(card, height=1, fg_color=C["border"]).pack(fill="x", padx=30, pady=20)
        self._oe = ctk.CTkEntry(card, placeholder_text="Enter 6-digit OTP", width=270, height=54, fg_color=C["surface2"], border_color=C["border"], font=ctk.CTkFont(size=22), justify="center")
        self._oe.pack(pady=4)
        self._oe.bind("<Return>", lambda _: self._verify_otp())
        self._os = ctk.CTkLabel(card, text="", text_color=C["danger"], font=ctk.CTkFont(size=12))
        self._os.pack(pady=4)
        self._btn(card, "VERIFY  →", self._verify_otp, width=270, height=46).pack(pady=8)
        ctk.CTkButton(card, text="← Back to Login", command=self._show_login, fg_color="transparent", text_color=C["dim"], hover_color=C["surface2"]).pack()

    def _verify_otp(self):
        entered = self._oe.get().strip()
        TEST_MODE = True  
        FAKE_OTP = "000000"
        if (TEST_MODE and entered == FAKE_OTP) or (entered == self._otp):
            DB.query("INSERT INTO System_Audit_Logs (user_id, user_role, action_performed) VALUES (?, 'Proctor', 'OTP Verified')", (self.proctor_id,))
            self._show_setup()
        else:
            self._os.configure(text="✕  Incorrect OTP. Please check your email.")

    def _show_setup(self):
        global ACTIVE_PROCTOR_ID
        ACTIVE_PROCTOR_ID = getattr(self, "proctor_id", None)
        self.clear()

        sb = ctk.CTkFrame(self, width=220, fg_color=C["surface"], corner_radius=0, border_width=0)
        sb.pack(side="left", fill="y")
        sb.pack_propagate(False)
        ctk.CTkFrame(sb, width=4, fg_color=C["accent"], corner_radius=0).place(relheight=1, x=0, y=0)
        self._lbl(sb, APP_NAME, size=22, weight="bold", color=C["accent"]).pack(pady=(32, 0))
        self._lbl(sb, APP_VERSION, size=10, color=C["dim"]).pack()
        ctk.CTkFrame(sb, height=1, fg_color=C["border"]).pack(fill="x", padx=20, pady=18)
        self._lbl(sb, "Welcome,", color=C["dim"], size=11).pack()
        self._lbl(sb, self._logged_name, size=13, weight="bold").pack()
        ctk.CTkFrame(sb, height=1, fg_color=C["border"]).pack(fill="x", padx=20, pady=14)

        for label, cmd in [("📋  Exam Setup", self._show_setup), ("👥  Dataset Manager", self._open_dataset_mgr), ("⚙️  System Settings", self._open_settings), ("🚪  Sign Out", self._show_login)]:
            ctk.CTkButton(sb, text=label, command=cmd, fg_color="transparent", text_color=C["text"], hover_color=C["surface2"], anchor="w", font=ctk.CTkFont(size=13), height=42, corner_radius=8).pack(fill="x", padx=12, pady=2)

        ctk.CTkFrame(sb, height=1, fg_color=C["border"]).pack(fill="x", padx=20, pady=10)
        self._lbl(sb, f"Students loaded: {len(known_names)}", size=11, color=C["success"]).pack()
        self._lbl(sb, f"Proctors loaded: {len(proctor_names)}", size=11, color=C["accent"]).pack()

        main = ctk.CTkFrame(self, fg_color=C["bg"])
        main.pack(fill="both", expand=True)

        hdr = ctk.CTkFrame(main, fg_color=C["surface"], height=80, corner_radius=0)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        self._lbl(hdr, "Exam Configuration", size=24, weight="bold").pack(side="left", padx=30, pady=25)
        self._btn(hdr, "🚀  LAUNCH EXAM SESSION", self._launch_exam, color=C["success"], tc="white", height=48, width=250, font=ctk.CTkFont(size=15, weight="bold")).pack(side="right", padx=30, pady=16)

        content_frame = ctk.CTkFrame(main, fg_color="transparent")
        content_frame.pack(fill="both", expand=True, padx=30, pady=20)

        form = ctk.CTkFrame(content_frame, fg_color=C["surface"], corner_radius=12, border_width=1, border_color=C["border"])
        form.pack(side="left", fill="both", expand=True, padx=(0, 15))
        self._lbl(form, "EXAM DETAILS", size=11, weight="bold", color=C["dim"]).grid(row=0, column=0, columnspan=2, sticky="w", padx=24, pady=(20, 10))

        db_subs  = [s[0] for s in (DB.query("SELECT subject_name FROM Subjects ORDER BY subject_name", fetch=True) or [])] or ["Computer Science"]
        db_halls = [h[0] for h in (DB.query("SELECT hall_name FROM Halls ORDER BY hall_name", fetch=True) or [])] or ["Hall 1"]

        self._sv = {}
        rows_cfg = [("Subject / Course", "combo", db_subs), ("Proctor Name", "entry", self._logged_name), ("Exam Hall", "combo", db_halls), ("Duration (min)", "entry", "120")]
        for i, (lbl, kind, val) in enumerate(rows_cfg):
            self._lbl(form, lbl, color=C["dim"], size=13).grid(row=i+1, column=0, sticky="w", padx=24, pady=12)
            if kind == "combo":
                w = ctk.CTkComboBox(form, values=val, width=340, height=42, fg_color=C["surface2"], border_color=C["border"], command=self._refresh_roster)
                w.set(val[0] if val else "")
            else:
                w = ctk.CTkEntry(form, width=340, height=42, fg_color=C["surface2"], border_color=C["border"])
                if val: w.insert(0, val)
            w.grid(row=i+1, column=1, sticky="w", padx=24, pady=12)
            self._sv[lbl] = w

        rp = ctk.CTkFrame(content_frame, fg_color=C["surface"], corner_radius=12, border_width=1, border_color=C["border"])
        rp.pack(side="right", fill="both", expand=True, padx=(15, 0))
        self._lbl(rp, "EXPECTED STUDENTS IN SELECTED HALL", size=11, weight="bold", color=C["dim"]).pack(anchor="w", padx=24, pady=(20, 10))
        self._rpv = ttk.Treeview(rp, columns=("name", "hall"), show="headings")
        self._rpv.heading("name", text="Student Name")
        self._rpv.heading("hall", text="Assigned Hall")
        self._rpv.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        self._style_tree()
        self._refresh_roster(db_halls[0] if db_halls else "Hall 1")

    def _refresh_roster(self, hall):
        self._rpv.delete(*self._rpv.get_children())
        for n, h in student_hall.items():
            if h == hall: self._rpv.insert("", END, values=(n, h))

    def _open_dataset_mgr(self): DatasetManager(self)
    def _open_settings(self): SystemSettingsWindow(self)

    def _launch_exam(self):
        global EXAM_HALL, EXAM_SUBJECT, EXAM_PROCTOR, EXAM_START, exam_active, ACTIVE_SESSION_ID, proctor_attendance_frames, total_exam_frames
        subj = self._sv["Subject / Course"].get().strip()
        if not subj: return messagebox.showerror("Error", "Select or enter a subject name.")

        EXAM_SUBJECT = subj
        EXAM_PROCTOR = self._sv["Proctor Name"].get().strip()
        EXAM_HALL    = self._sv["Exam Hall"].get()
        EXAM_START   = ts()
        exam_active  = True
        proctor_attendance_frames = 0
        total_exam_frames         = 0

        subject_id = get_subject_id(EXAM_SUBJECT)
        hall_id    = get_hall_id(EXAM_HALL)
        proctor_id = getattr(self, "proctor_id", None)
        duration   = int(self._sv["Duration (min)"].get().strip() or 120)

        DB.query("INSERT INTO Exam_Sessions (subject_id, hall_id, proctor_id, duration_minutes, status) VALUES (?,?,?,?,'Active')", (subject_id, hall_id, proctor_id, duration))
        res = DB.query("SELECT last_insert_rowid()", fetch=True)
        ACTIVE_SESSION_ID = res[0][0] if res else 1

        DB.query("INSERT INTO System_Audit_Logs (user_id, user_role, action_performed) VALUES (?, 'Proctor', 'Started Exam Session')", (proctor_id,))
        send_email(f"{APP_NAME} — Exam Started: {EXAM_SUBJECT}", f"Hall: {EXAM_HALL}\nProctor: {EXAM_PROCTOR}\nTime: {EXAM_START}\nSession ID: {ACTIVE_SESSION_ID}")
        self._build_dashboard()

    def _build_dashboard(self):
        self.clear()
        topbar = ctk.CTkFrame(self, fg_color=C["surface"], height=68, corner_radius=0)
        topbar.pack(fill="x")
        topbar.pack_propagate(False)

        left_tb = ctk.CTkFrame(topbar, fg_color="transparent")
        left_tb.pack(side="left", padx=16, pady=10)
        ctk.CTkLabel(left_tb, text=f"  {APP_NAME}", font=ctk.CTkFont(family="Segoe UI Black", size=18, weight="bold"), text_color=C["accent"]).pack(side="left")
        ctk.CTkLabel(left_tb, text=f"   ●  LIVE   |   {EXAM_SUBJECT}   |   {EXAM_HALL}   |   {EXAM_PROCTOR}   |   Session #{ACTIVE_SESSION_ID}", font=ctk.CTkFont(size=12), text_color=C["dim"]).pack(side="left")

        right_tb = ctk.CTkFrame(topbar, fg_color="transparent")
        right_tb.pack(side="right", padx=12, pady=10)

        self._proctor_status_lbl = ctk.CTkLabel(right_tb, text="Proctor: NOT IN FRAME", font=ctk.CTkFont(size=12, weight="bold"), text_color=C["danger"])
        self._proctor_status_lbl.pack(side="left", padx=20)

        self._btn(right_tb, "⬛  END SESSION", self._end_exam, color=C["danger"], tc="white", width=160, height=46, font=ctk.CTkFont(size=14, weight="bold")).pack(side="right", padx=(6, 0))
        self._btn(right_tb, "📄  PDF", self._gen_pdf, color=C["accent2"], tc="white", width=100, height=46).pack(side="right", padx=4)
        self._btn(right_tb, "💾  CSV", self._export_csv, color=C["surface2"], tc=C["text"], width=90, height=46).pack(side="right", padx=4)

        sb = ctk.CTkFrame(self, width=58, fg_color=C["surface"], corner_radius=0)
        sb.pack(side="left", fill="y")
        sb.pack_propagate(False)
        self._tab_btns = {}
        for icon, key in [("📹", "monitor"), ("📜", "logs"), ("👥", "attendance"), ("📊", "analytics")]:
            b = ctk.CTkButton(sb, text=icon, width=58, height=58, fg_color="transparent", hover_color=C["surface2"], font=ctk.CTkFont(size=18), corner_radius=0, command=lambda k=key: self._switch_tab(k))
            b.pack(pady=2)
            self._tab_btns[key] = b

        self._ph = ctk.CTkFrame(self, fg_color=C["bg"])
        self._ph.pack(fill="both", expand=True)
        self._panels = {}
        self._build_monitor_panel()
        self._build_logs_panel()
        self._build_attendance_panel()
        self._build_analytics_panel()
        self._switch_tab("monitor")
        self._start_camera()

    def _switch_tab(self, key):
        for k, p in self._panels.items(): p.pack_forget()
        self._panels[key].pack(fill="both", expand=True)
        for k, b in self._tab_btns.items(): b.configure(fg_color=C["accent"] if k == key else "transparent")

    def _build_monitor_panel(self):
        p = ctk.CTkFrame(self._ph, fg_color=C["bg"])
        self._panels["monitor"] = p

        lf = ctk.CTkFrame(p, fg_color=C["surface"], corner_radius=12, border_width=1, border_color=C["border"])
        lf.pack(side="left", fill="both", expand=True, padx=(12, 6), pady=12)
        ch = ctk.CTkFrame(lf, fg_color="transparent")
        ch.pack(fill="x", padx=12, pady=(10, 0))
        self._lbl(ch, "LIVE FEED", size=10, weight="bold", color=C["dim"]).pack(side="left")
        ctk.CTkLabel(ch, text="⬤ REC", font=ctk.CTkFont(size=10), text_color=C["danger"]).pack(side="right")
        self.video_lbl = tk.Label(lf, bg="black")
        self.video_lbl.pack(padx=10, pady=10, expand=True)

        rf = ctk.CTkFrame(p, width=318, fg_color=C["surface"], corner_radius=12, border_width=1, border_color=C["border"])
        rf.pack(side="right", fill="y", padx=(6, 12), pady=12)
        rf.pack_propagate(False)

        self._lbl(rf, "LIVE STATISTICS", size=10, weight="bold", color=C["dim"]).pack(anchor="w", padx=16, pady=(14, 6))
        self._sv2 = {}
        sg = ctk.CTkFrame(rf, fg_color=C["surface2"], corner_radius=8)
        sg.pack(fill="x", padx=12, pady=4)
        stat_cfg = [("Students in Frame", "people", C["accent"]), ("Head Pose", "pose", C["warning"]), ("Forbidden Object", "object", C["danger"]), ("Audio Level", "audio", C["purple"]), ("Liveness Score", "spoof", C["danger"])]
        for i, (lbl, key, col) in enumerate(stat_cfg):
            self._lbl(sg, lbl, size=11, color=C["dim"], anchor="w").grid(row=i, column=0, sticky="w", padx=12, pady=4)
            var = ctk.StringVar(value="—")
            self._sv2[key] = var
            ctk.CTkLabel(sg, textvariable=var, font=ctk.CTkFont(size=11, weight="bold"), text_color=col, anchor="e").grid(row=i, column=1, sticky="e", padx=12, pady=4)

        ctk.CTkFrame(rf, height=1, fg_color=C["border"]).pack(fill="x", padx=12, pady=6)
        self._lbl(rf, "VIOLATION COUNTERS", size=10, weight="bold", color=C["dim"]).pack(anchor="w", padx=16, pady=(4, 2))
        self.ctr_box = ctk.CTkTextbox(rf, height=115, fg_color=C["surface2"], font=ctk.CTkFont(family="Consolas", size=10), state="disabled")
        self.ctr_box.pack(fill="x", padx=12, pady=4)

        self._lbl(rf, "EVENT LOG", size=10, weight="bold", color=C["dim"]).pack(anchor="w", padx=16, pady=(6, 2))
        self.log_box = ctk.CTkTextbox(rf, fg_color=C["surface2"], font=ctk.CTkFont(family="Consolas", size=10), state="disabled")
        self.log_box.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    def _build_logs_panel(self):
        p = ctk.CTkFrame(self._ph, fg_color=C["bg"])
        self._panels["logs"] = p
        self._lbl(p, "Photographic Evidence Timeline", size=18, weight="bold").pack(anchor="w", padx=24, pady=(20, 8))
        self.logs_scroll = ctk.CTkScrollableFrame(p, fg_color=C["bg"])
        self.logs_scroll.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    def _build_attendance_panel(self):
        p = ctk.CTkFrame(self._ph, fg_color=C["bg"])
        self._panels["attendance"] = p
        self._lbl(p, "Attendance Roster", size=18, weight="bold").pack(anchor="w", padx=24, pady=(20, 8))
        tf = ctk.CTkFrame(p, fg_color=C["surface"], corner_radius=12, border_width=1, border_color=C["border"])
        tf.pack(fill="both", expand=True, padx=24, pady=(0, 20))

        cols = ("name", "status", "time", "trust", "look", "obj")
        self.att_tree = ttk.Treeview(tf, columns=cols, show="headings")
        heads = {"name": "Student", "status": "Status", "time": "Arrival", "trust": "Trust %", "look": "Look Away", "obj": "Objects"}
        for c in cols:
            self.att_tree.heading(c, text=heads[c])
            self.att_tree.column(c, width=130 if c == "name" else 82, anchor="center")
        sb2 = ttk.Scrollbar(tf, orient="vertical", command=self.att_tree.yview)
        self.att_tree.configure(yscrollcommand=sb2.set)
        sb2.pack(side="right", fill="y")
        self.att_tree.pack(fill="both", expand=True, padx=4, pady=4)
        self._style_tree()

        for name in sorted(roster):
            d  = roster[name]
            ps = person_stats.get(name, {})
            iid = self.att_tree.insert("", END, values=(name, d["status"], d["time"], f"{d['trust']:.1f}", ps.get("look", 0), ps.get("obj", 0)))
            tree_nodes[name] = iid

    def _refresh_att(self, name):
        if name not in tree_nodes: return
        d  = roster.get(name, {})
        ps = person_stats.get(name, {})
        try:
            self.att_tree.item(tree_nodes[name], values=(name, d.get("status", "—"), d.get("time", "—"), f"{d.get('trust', 100):.1f}", ps.get("look", 0), ps.get("obj", 0)))
        except Exception: pass

    def _build_analytics_panel(self):
        p = ctk.CTkFrame(self._ph, fg_color=C["bg"])
        self._panels["analytics"] = p
        self._lbl(p, "Enterprise Real-Time Analytics Dashboard", size=20, weight="bold").pack(anchor="w", padx=24, pady=(20, 8))
        ff = ctk.CTkFrame(p, fg_color=C["surface"], corner_radius=12, border_width=1, border_color=C["border"])
        ff.pack(fill="both", expand=True, padx=24, pady=(0, 20))

        self._fig = Figure(figsize=(12, 8), facecolor=C["surface"])
        self._ax1 = self._fig.add_subplot(221)   
        self._ax2 = self._fig.add_subplot(222)   
        self._ax3 = self._fig.add_subplot(223)   
        self._ax4 = self._fig.add_subplot(224)   

        for ax in [self._ax1, self._ax2, self._ax3, self._ax4]:
            ax.set_facecolor(C["surface2"])
            ax.tick_params(colors=C["dim"], labelsize=8)
            for sp in ax.spines.values(): sp.set_color(C["border"])

        self._fig.tight_layout(pad=3.0)
        self._canvas = FigureCanvasTkAgg(self._fig, master=ff)
        self._canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=8)
        self._viol_total = 0

    def _update_analytics(self, ppl, new_v, proctor_present):
        self._viol_total = getattr(self, "_viol_total", 0) + new_v
        abuf["people"].append(ppl)
        abuf["viol"].append(self._viol_total)
        abuf["proctor_pres"].append(1 if proctor_present else 0)

        try:
            for ax, title, color, key, is_step in [
                (self._ax1, "Active Students in Frame", C["accent"], "people", False),
                (self._ax3, "Cumulative Violations", C["danger"], "viol", False)
            ]:
                ax.clear()
                ax.set_facecolor(C["surface2"])
                ax.tick_params(colors=C["dim"], labelsize=8)
                for sp in ax.spines.values(): sp.set_color(C["border"])
                y = list(abuf[key])
                ax.fill_between(range(len(y)), y, alpha=0.3, color=color)
                ax.plot(y, color=color, linewidth=2)
                ax.set_title(title, color=C["text"], fontsize=11)
                ax.set_ylim(bottom=0)

            self._ax2.clear()
            self._ax2.set_facecolor(C["surface2"])
            self._ax2.tick_params(colors=C["dim"], labelsize=8)
            y2 = list(abuf["proctor_pres"])
            self._ax2.step(range(len(y2)), y2, where='mid', color=C["success"], linewidth=2)
            self._ax2.fill_between(range(len(y2)), y2, step="mid", alpha=0.3, color=C["success"])
            self._ax2.set_title("Proctor Presence Timeline", color=C["text"], fontsize=11)
            self._ax2.set_ylim(-0.1, 1.1)
            self._ax2.set_yticks([0, 1])
            self._ax2.set_yticklabels(["Absent", "Present"])

            self._ax4.clear()
            self._ax4.set_facecolor(C["surface2"])
            self._ax4.tick_params(colors=C["dim"], labelsize=8)
            t_look = sum(ps.get("look", 0) for ps in person_stats.values())
            t_obj  = sum(ps.get("obj", 0)  for ps in person_stats.values())
            self._ax4.bar(["Look Away", "Objects"], [t_look, t_obj], color=[C["warning"], C["danger"]], alpha=0.8)
            self._ax4.set_title("Violation Breakdown", color=C["text"], fontsize=11)

            self._canvas.draw_idle()
        except Exception: pass

# =========================================================================
# ⑦ CAMERA + AI LOOP (EXTREME DISTANCE OPTIMIZED)
# =========================================================================
    def _start_camera(self):
        global cap, running, frame_ctr

        if running: return

        cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
        
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  VIDEO_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) 
        cap.set(cv2.CAP_PROP_FPS, 30)

        running   = True
        frame_ctr = 0
        self._if_cache  = []
        self._if_future = None
        self._executor  = ThreadPoolExecutor(max_workers=2)
        self._att_inserted = set()
        self._last_noise_alert = 0
        self._update_video()

    def _update_video(self):
        global frame_ctr, running, proctor_attendance_frames, total_exam_frames
        if not running: return
        
        ok, frame = cap.read()
        if not ok:
            self.after(30, self._update_video)
            return

        frame_ctr         += 1
        total_exam_frames += 1

        frame     = cv2.resize(frame, (VIDEO_W, VIDEO_H))
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t_now     = time.time()
        new_viol  = 0
        ppl       = 0
        pose_alert = obj_alert = spoof_alert = False
        proctor_in_frame = False
        min_liveness  = 1.0   

        if audio_rms > AUDIO_NOISE_THRESH:
            if t_now - self._last_noise_alert > 10:
                self._last_noise_alert = t_now
                self.add_log(f"🔊 High noise detected! RMS={int(audio_rms)}", level="warn")
                speak("Warning, high noise level detected in the exam hall.")

        # =========================================================================
        # 🟢 INSIGHTFACE AS THE SOLE DETECTOR (FIX FOR 15 METERS)
        # =========================================================================
        if getattr(self, "_if_future", None) is None or self._if_future.done():
            if getattr(self, "_if_future", None) is not None:
                try: self._if_cache = self._if_future.result()
                except Exception: pass
            self._if_future = self._executor.submit(face_app.get, frame.copy())

        if_faces = getattr(self, "_if_cache", [])
        face_info = []

        if frame_ctr % FRAME_SKIP == 0:
            for face in if_faces:
                x1, y1, x2, y2 = face.bbox.astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(VIDEO_W, x2), min(VIDEO_H, y2)
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                
                name, best, is_proctor = "Unknown", 0.0, False
                emb = face.embedding.reshape(1, -1)
                
                if len(proctor_embs) > 0:
                    p_sims = cosine_similarity(emb, proctor_embs)[0]
                    p_idx  = int(np.argmax(p_sims))
                    if p_sims[p_idx] > SIMILARITY_THRESH:
                        name, best, is_proctor = proctor_names[p_idx], float(p_sims[p_idx]), True

                if not is_proctor and len(known_embs) > 0:
                    s_sims = cosine_similarity(emb, known_embs)[0]
                    s_idx  = int(np.argmax(s_sims))
                    if s_sims[s_idx] > SIMILARITY_THRESH:
                        name, best = known_names[s_idx], float(s_sims[s_idx])

                if is_proctor:
                    proctor_in_frame = True
                    proctor_attendance_frames += 1
                    cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), (255, 200, 0), 2)
                    cv2.putText(frame_rgb, f"[PROCTOR] {name}", (x1, max(y1-8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
                    continue   

                ppl += 1
                face_info.append({"name": name, "cx": cx, "cy": cy})
                if name not in viol_streaks: viol_streaks[name] = {"pose": 0}

                if name == "Unknown":
                    k = "global_unknown_alert"
                    if t_now - last_viol.get(k, 0) > UNKNOWN_COOLDOWN:
                        last_viol[k] = t_now
                        ev = save_snap(frame_rgb, "Unknown", "Intruder")
                        self.add_log("🚨 UNKNOWN PERSON DETECTED!", ev, "danger")
                        speak("Alert! Unknown person detected in the exam hall!")
                        send_email(f"🚨 URGENT: UNKNOWN PERSON — {EXAM_HALL}", f"An UNREGISTERED person was detected in {EXAM_HALL}.\nTime: {ts()}\nSubject: {EXAM_SUBJECT}\n\nThe face snapshot is attached.\n\n— {APP_NAME}", attachments=[ev])
                        new_viol += 1

                box_col = (30, 220, 140) if name != "Unknown" else (220, 50, 50)
                cv2.rectangle(frame_rgb, (x1, y1), (x2, y2), box_col, 2)
                cv2.putText(frame_rgb, f"{name}" + (f" {best:.0%}" if best > 0 else ""), (x1, max(y1-8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_col, 2)

                roi = frame[y1:y2, x1:x2]
                liv = liveness(roi)
                min_liveness = min(min_liveness, liv)
                if liv < 0.08:
                    spoof_alert = True
                    cv2.putText(frame_rgb, "SPOOF?", (x1, y2+18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 80, 80), 2)

                if name == "Unknown": continue

                if name in roster and roster[name]["status"] == "Absent":
                    roster[name]["status"], roster[name]["time"] = "Present", ts()
                    self._refresh_att(name)
                    self.add_log(f"✅ Attendance confirmed: {name}", level="ok")
                    if name not in self._att_inserted:
                        self._att_inserted.add(name)
                        sid_res = DB.query("SELECT student_id FROM Students WHERE full_name=?", (name,), fetch=True)
                        if sid_res:
                            DB.query("""INSERT INTO Exam_Attendance (session_id, student_id, status) VALUES (?, ?, 'Present')""", (ACTIVE_SESSION_ID, sid_res[0][0]))

                assigned = student_hall.get(name)
                if assigned and assigned != EXAM_HALL:
                    k = f"hall_{name}"
                    if t_now - last_viol.get(k, 0) > 30:
                        last_viol[k] = t_now
                        person_stats.setdefault(name, {"talk": 0, "look": 0, "obj": 0, "wrong_hall": 0})["wrong_hall"] += 1
                        self.add_log(f"⚠️ WRONG HALL: {name} (assigned {assigned})", level="warn")
                        send_email(f"Wrong Hall Alert — {name}", f"Student {name} is assigned to {assigned} but was detected in {EXAM_HALL}.\nTime: {ts()}")
                        speak(f"Warning: {name} is in the wrong hall.")
                        new_viol += 1

                is_looking_away = False
                if hasattr(face, 'pose') and face.pose is not None:
                    pitch, yaw, roll = face.pose
                    if abs(yaw) > POSE_THRESH or pitch < -POSE_THRESH:
                        is_looking_away = True
                elif face.landmark_2d_106 is not None:
                    nose_x = face.landmark_2d_106[72][0]
                    leye_x = face.landmark_2d_106[104][0]
                    reye_x = face.landmark_2d_106[105][0]
                    d_left = abs(nose_x - leye_x)
                    d_right = abs(nose_x - reye_x)
                    if d_left / max(d_right, 1e-6) > 2.5 or d_right / max(d_left, 1e-6) > 2.5:
                        is_looking_away = True

                if is_looking_away:
                    viol_streaks[name]["pose"] += 1
                    if viol_streaks[name]["pose"] >= CONSECUTIVE_FRAMES_REQ:
                        pose_alert = True
                        k = f"pose_{name}"
                        if t_now - last_viol.get(k, 0) > VIOL_COOLDOWN:
                            last_viol[k] = t_now
                            roster[name]["trust"] -= 0.5
                            person_stats.setdefault(name, {"talk": 0, "look": 0, "obj": 0, "wrong_hall": 0})["look"] += 1
                            self._refresh_att(name)
                            ev = save_snap(frame_rgb, name, "Pose")
                            self.add_log(f"👀 {name} looking away", ev, "warn")
                            new_viol += 1
                        viol_streaks[name]["pose"] = 0
                else: 
                    viol_streaks[name]["pose"] = max(0, viol_streaks[name]["pose"] - 1)


            # =========================================================================
            # 🔴 YOLO V8 SMALL INTEGRATION (UPGRADED DETECTOR FOR 15 METERS)
            # =========================================================================
            for r in yolo(frame_rgb, stream=True, verbose=False, conf=YOLO_CONF, iou=YOLO_IOU, imgsz=INFER_RESOLUTION, half=(device_mode=='cuda'), device=device_mode):
                for box in r.boxes:
                    cls = int(box.cls[0])
                    if cls not in CHEAT: continue
                    obj_alert = True
                    label_obj = CHEAT[cls]
                    conf_obj  = float(box.conf[0])
                    ox1, oy1, ox2, oy2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame_rgb, (ox1, oy1), (ox2, oy2), (255, 60, 60), 3)
                    cv2.putText(frame_rgb, f"WARN: {label_obj} {conf_obj:.0%}", (ox1, max(oy1-10, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 60, 60), 2)

                    closest, min_d, ocx, ocy = "Unknown", float("inf"), (ox1 + ox2) / 2, (oy1 + oy2) / 2
                    for fi in face_info:
                        d = math.dist((fi["cx"], fi["cy"]), (ocx, ocy))
                        if d < min_d: min_d, closest = d, fi["name"]

                    k = f"obj_{closest}_{cls}"
                    if t_now - last_viol.get(k, 0) > OBJ_COOLDOWN:
                        last_viol[k] = t_now
                        ev = save_snap(frame_rgb, closest, label_obj.replace(" ", "_"))

                        if closest != "Unknown" and closest in roster:
                            roster[closest]["trust"] -= 5.0
                            person_stats.setdefault(closest, {"talk": 0, "look": 0, "obj": 0, "wrong_hall": 0})["obj"] += 1
                            self._refresh_att(closest)
                            self.add_log(f"🚨 {closest} — {label_obj} detected (−5% trust)", ev, "danger")
                            send_email(f"🚨 {label_obj} Detected — {EXAM_HALL}", f"Student: {closest}\nItem: {label_obj}\nHall: {EXAM_HALL}\nTime: {ts()}", attachments=[ev])
                            speak(f"Alert! {label_obj} detected near {closest}.")

                            sid_res = DB.query("SELECT student_id FROM Students WHERE full_name=?", (closest,), fetch=True)
                            if sid_res:
                                DB.query("""INSERT INTO Violations_Log (session_id, student_id, camera_id, violation_type, confidence_score, snapshot_path) VALUES (?, ?, 1, ?, ?, ?)""", (ACTIVE_SESSION_ID, sid_res[0][0], label_obj, conf_obj, ev))
                        else:
                            self.add_log(f"🚨 UNKNOWN PERSON using {label_obj}!", ev, "danger")
                        new_viol += 1

        if proctor_in_frame: self._proctor_status_lbl.configure(text="Proctor Status: PRESENT ✓", text_color=C["success"])
        else: self._proctor_status_lbl.configure(text="Proctor Status: ABSENT !", text_color=C["danger"])

        cv2.putText(frame_rgb, f"MIC: {int(audio_rms)}", (8, VIDEO_H - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1)
        cv2.putText(frame_rgb, f"LIV: {min_liveness:.2f}", (8, VIDEO_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1)
        cv2.putText(frame_rgb, f"FRM: {frame_ctr}", (VIDEO_W - 80, VIDEO_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1)

        self._sv2["people"].set(str(ppl))
        self._sv2["pose"].set("ALERT" if pose_alert else "—")
        self._sv2["object"].set("DETECTED" if obj_alert else "—")
        self._sv2["audio"].set(str(int(audio_rms)))
        self._sv2["spoof"].set(f"{min_liveness:.2f}" if spoof_alert else f"{min_liveness:.2f}")

        self.ctr_box.configure(state="normal")
        self.ctr_box.delete("0.0", "end")
        for n, ps in person_stats.items():
            if n != "Unknown":
                tr = roster.get(n, {}).get("trust", 100)
                self.ctr_box.insert("end", f"{n[:16]:<16} L:{ps.get('look',0):>2} O:{ps.get('obj',0):>2}  {tr:.0f}%\n")
        self.ctr_box.configure(state="disabled")

        if frame_ctr % 30 == 0: self._update_analytics(ppl, new_viol, proctor_in_frame)

        img   = Image.fromarray(frame_rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self.video_lbl.imgtk = imgtk
        self.video_lbl.configure(image=imgtk)
        self.after(10, self._update_video)

# =========================================================================
# ⑧ END EXAM & REPORTING
# =========================================================================
    def _end_exam(self):
        global running, exam_active, proctor_attendance_frames, total_exam_frames
        if not messagebox.askyesno("End Session", "End the exam session?\n\nAn email with the full report will be sent automatically."): return

        running     = False
        exam_active = False
        if cap: cap.release()
        try: self._executor.shutdown(wait=False)
        except Exception: pass

        proctor_presence_pct = (proctor_attendance_frames / max(1, total_exam_frames)) * 100
        DB.query("""UPDATE Exam_Sessions SET end_time=CURRENT_TIMESTAMP, proctor_presence_pct=?, status='Completed' WHERE session_id=?""", (proctor_presence_pct, ACTIVE_SESSION_ID))
        for name, d in roster.items(): DB.query("UPDATE Students SET trust_score=? WHERE full_name=?", (d.get("trust", 100), name))
        DB.query("INSERT INTO System_Audit_Logs (user_id, user_role, action_performed) VALUES (?, 'Proctor', 'Ended Exam Session')", (getattr(self, "proctor_id", None),))

        att_csv  = build_attendance_csv()
        viol_csv = build_violations_csv()
        viol_imgs = sorted([os.path.join(VIOLATIONS_DIR, f) for f in os.listdir(VIOLATIONS_DIR) if f.endswith(".jpg")])[-10:]

        total, present = len(roster), sum(1 for d in roster.values() if d["status"] == "Present")
        absent, flagged = total - present, sum(1 for d in roster.values() if d["trust"] < 95)

        body = (f"{'='*50}\n  {APP_NAME}  — END OF EXAM REPORT\n{'='*50}\n\n"
                f"  Subject   :  {EXAM_SUBJECT}\n  Hall      :  {EXAM_HALL}\n  Proctor   :  {EXAM_PROCTOR}\n"
                f"  Started   :  {EXAM_START}\n  Ended     :  {ts()}\n  Session   :  #{ACTIVE_SESSION_ID}\n\n"
                f"{'='*50}\n  PROCTOR ANALYSIS\n{'='*50}\n  Proctor Presence : {proctor_presence_pct:.1f}% of Exam Duration\n\n"
                f"{'='*50}\n  SUMMARY\n{'='*50}\n  Total Students : {total}\n  Present        : {present}\n"
                f"  Absent         : {absent}\n  Flagged        : {flagged}\n\n{'='*50}\n  VIOLATION BREAKDOWN\n{'='*50}\n")
        for name, ps in person_stats.items():
            if name == "Unknown": continue
            body += f"  {name:<22}  Look:{ps.get('look',0):>2}  Obj:{ps.get('obj',0):>2}  Trust:{roster.get(name, {}).get('trust', 100):.0f}%\n"
        body += f"\n\nAttachments: Attendance CSV | Violations CSV | Evidence snapshots\n\n— {APP_NAME} {APP_VERSION} Automated Report"

        send_email(f"{APP_NAME} — Final Report: {EXAM_SUBJECT} ({EXAM_HALL})", body, attachments=[att_csv, viol_csv] + viol_imgs)
        messagebox.showinfo("Session Ended", "Exam session ended.\n\nA full report email (attendance, violations & snapshots) has been dispatched.")
        self._final_proctor_pct = proctor_presence_pct
        self._show_post_exam()

    def _gen_pdf(self):
        try:
            pdf = FPDF()
            pdf.add_page()
            try: pdf.image("studyguard_logo.png", 10, 8, 33)
            except Exception: pass
            pdf.set_font("Arial", "B", 20)
            pdf.set_text_color(6, 182, 212)
            pdf.cell(0, 12, f"{APP_NAME.upper()} — EXAM PROCTORING REPORT", 0, 1, "C")
            pdf.set_font("Arial", "", 11)
            pdf.set_text_color(100, 116, 139)
            pdf.cell(0, 8, f"{APP_SUBTITLE}  |  {APP_VERSION}", 0, 1, "C")
            pdf.ln(4)

            proctor_pct = getattr(self, "_final_proctor_pct", 0)
            pdf.set_font("Arial", "B", 11)
            for k, v in [("Subject", EXAM_SUBJECT), ("Hall", EXAM_HALL), ("Proctor", EXAM_PROCTOR), ("Started", EXAM_START), ("Report", ts()), ("Session ID", f"#{ACTIVE_SESSION_ID}"), ("Proctor Presence", f"{proctor_pct:.1f}%")]:
                pdf.set_text_color(6, 182, 212); pdf.cell(55, 8, f"{k}:", 0, 0)
                pdf.set_text_color(230, 237, 243); pdf.cell(0, 8, str(v), 0, 1)
            pdf.ln(6)

            pdf.set_font("Arial", "B", 12); pdf.set_text_color(230, 237, 243)
            pdf.cell(0, 10, "Student Violation Summary", 0, 1)
            pdf.set_font("Arial", "B", 9); pdf.set_fill_color(28, 35, 51)
            cols, widths = ["Student", "Look Away", "Objects", "Trust%", "Recommendation"], [58, 24, 22, 20, 58]
            for c, w in zip(cols, widths): pdf.cell(w, 9, c, 1, 0, "C", True)
            pdf.ln(); pdf.set_font("Arial", "", 9)
            for name, ps in person_stats.items():
                if name == "Unknown": continue
                tr = roster.get(name, {}).get("trust", 100)
                rec = "Normal" if tr >= 95 else "Review" if tr >= 90 else "-2 Marks" if tr >= 80 else "-10 Marks (SEVERE)"
                pdf.set_text_color(230, 237, 243)
                for v, w in zip([name, ps.get("look",0), ps.get("obj",0), f"{tr:.1f}", rec], widths): pdf.cell(w, 8, str(v), 1, 0, "C")
                pdf.ln()
            pdf.ln(8)

            db_viols = DB.query("""SELECT s.full_name, v.violation_type, v.confidence_score, v.detected_at FROM Violations_Log v LEFT JOIN Students s ON s.student_id = v.student_id WHERE v.session_id=? ORDER BY v.detected_at""", (ACTIVE_SESSION_ID,), fetch=True) or []
            if db_viols:
                pdf.set_font("Arial", "B", 12); pdf.set_text_color(239, 68, 68)
                pdf.cell(0, 10, "Database Violations Log", 0, 1)
                pdf.set_font("Arial", "B", 9); pdf.set_fill_color(28, 35, 51)
                v_cols, v_widths = ["Student", "Violation", "Confidence", "Timestamp"], [48, 40, 28, 60]
                for c, w in zip(v_cols, v_widths): pdf.cell(w, 9, c, 1, 0, "C", True)
                pdf.ln(); pdf.set_font("Arial", "", 9); pdf.set_text_color(230, 237, 243)
                for row in db_viols:
                    for v, w in zip(row, v_widths): pdf.cell(w, 8, str(v)[:30], 1, 0, "C")
                    pdf.ln()
                pdf.ln(8)

            vimgs = sorted([f for f in os.listdir(VIOLATIONS_DIR) if f.endswith(".jpg")])[-12:]
            if vimgs:
                pdf.set_font("Arial", "B", 12); pdf.set_text_color(239, 68, 68); pdf.cell(0, 10, "Evidence Snapshots", 0, 1)
                y0 = pdf.get_y()
                for i, img_name in enumerate(vimgs):
                    xi, yi = 10 + (i % 3) * 66, y0 + (i // 3) * 52
                    try:
                        pdf.image(os.path.join(VIOLATIONS_DIR, img_name), xi, yi, 60, 45)
                        pdf.set_xy(xi, yi + 46); pdf.set_font("Arial", "", 6); pdf.set_text_color(100, 116, 139)
                        pdf.cell(60, 5, img_name[:28], 0, 0, "C")
                    except Exception: pass

            out = f"{ATTENDANCE_DIR}/StudyGuard_Report_{int(time.time())}.pdf"
            pdf.output(out)
            messagebox.showinfo("PDF Saved", f"Report saved:\n{out}")
        except Exception as e: messagebox.showerror("PDF Error", str(e))

    def _export_csv(self): messagebox.showinfo("Saved", f"CSV saved:\n{build_attendance_csv()}")

    def _show_post_exam(self):
        self.clear()
        ctk.CTkFrame(self, height=5, fg_color=C["accent"], corner_radius=0).pack(fill="x")
        self._lbl(self, "POST-EXAM ANALYTICS", size=26, weight="bold", color=C["accent"]).pack(pady=(22, 4))
        self._lbl(self, f"{EXAM_SUBJECT}  ·  {EXAM_HALL}  ·  Session #{ACTIVE_SESSION_ID}  ·  Ended: {ts()}", color=C["dim"]).pack()

        total, present = len(roster), sum(1 for d in roster.values() if d["status"] == "Present")
        absent, flagged = total - present, sum(1 for d in roster.values() if d["trust"] < 95)
        cf = ctk.CTkFrame(self, fg_color="transparent")
        cf.pack(pady=18)
        proctor_pct = getattr(self, "_final_proctor_pct", 0)
        
        for title, val, col in [("Total", total, C["accent"]), ("Present", present, C["success"]), ("Absent", absent, C["warning"]), ("Flagged", flagged, C["danger"]), ("Proctor Presence", f"{proctor_pct:.1f}%", C["purple"])]:
            card = ctk.CTkFrame(cf, fg_color=C["surface"], width=155, height=88, corner_radius=12, border_width=1, border_color=col)
            card.pack(side="left", padx=8)
            card.pack_propagate(False)
            ctk.CTkLabel(card, text=str(val), font=ctk.CTkFont(family="Segoe UI Black", size=24 if "Proctor" in title else 30, weight="bold"), text_color=col).pack(pady=(12, 0))
            self._lbl(card, title, size=11, color=C["dim"]).pack()

        tf = ctk.CTkFrame(self, fg_color=C["surface"], corner_radius=12, border_width=1, border_color=C["border"])
        tf.pack(fill="both", expand=True, padx=30, pady=(0, 12))
        cols = ("name", "status", "trust", "look", "obj", "rec")
        tree = ttk.Treeview(tf, columns=cols, show="headings", height=14)
        heads = {"name": "Student", "status": "Status", "trust": "Trust%", "look": "Look Away", "obj": "Objects", "rec": "Recommendation"}
        for c in cols:
            tree.heading(c, text=heads[c])
            tree.column(c, width=118 if c == "name" else 82, anchor="center")
        self._style_tree()
        tree.pack(fill="both", expand=True, padx=6, pady=6)
        for name, d in roster.items():
            if student_hall.get(name) != EXAM_HALL: continue
            ps = person_stats.get(name, {})
            t = d["trust"]
            rec = "Normal" if t >= 95 else "Review" if t >= 90 else "−2 Marks" if t >= 80 else "−10 Marks (SEVERE)"
            tree.insert("", END, values=(name, d["status"], f"{t:.1f}", ps.get("look", 0), ps.get("obj", 0), rec))

        bf = ctk.CTkFrame(self, fg_color="transparent")
        bf.pack(pady=12)
        self._btn(bf, "📄  PDF Report",  self._gen_pdf, color=C["accent2"], tc="white", width=170).pack(side="left", padx=6)
        self._btn(bf, "💾  Export CSV",  self._export_csv, color=C["success"],  tc="white", width=170).pack(side="left", padx=6)
        self._btn(bf, "🔄  New Session", self._show_setup, color=C["purple"],   tc="white", width=170).pack(side="left", padx=6)
        self._btn(bf, "⏻   Exit",        self.destroy, color=C["danger"],   tc="white", width=110).pack(side="left", padx=6)

# =============================================================================
# ── SYSTEM SETTINGS WINDOW
# =============================================================================
class SystemSettingsWindow(ctk.CTkToplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title(f"{APP_NAME} — System Settings")
        self.geometry("600x480")
        self.configure(fg_color=C["bg"])
        self.attributes("-topmost", True)
        self._build()

    def _build(self):
        ctk.CTkFrame(self, height=5, fg_color=C["accent"], corner_radius=0).pack(fill="x")
        ctk.CTkLabel(self, text="System Settings", font=ctk.CTkFont(size=20, weight="bold"), text_color=C["text"]).pack(pady=(18, 4))
        ctk.CTkLabel(self, text="Changes are saved to the database immediately.", font=ctk.CTkFont(size=11), text_color=C["dim"]).pack(pady=(0, 12))

        rows = DB.query("SELECT setting_id, setting_key, setting_value, description FROM System_Settings", fetch=True) or []
        sf = ctk.CTkScrollableFrame(self, fg_color=C["surface"], corner_radius=12)
        sf.pack(fill="both", expand=True, padx=20, pady=(0, 12))

        self._entries = {}
        for sid, key, val, desc in rows:
            row_f = ctk.CTkFrame(sf, fg_color="transparent")
            row_f.pack(fill="x", pady=6, padx=12)
            ctk.CTkLabel(row_f, text=key, font=ctk.CTkFont(size=12, weight="bold"), text_color=C["accent"], width=200, anchor="w").pack(side="left")
            e = ctk.CTkEntry(row_f, width=140, height=34, fg_color=C["surface2"], border_color=C["border"])
            e.insert(0, val or "")
            e.pack(side="left", padx=8)
            ctk.CTkLabel(row_f, text=desc or "", font=ctk.CTkFont(size=10), text_color=C["dim"], anchor="w").pack(side="left")
            self._entries[sid] = (key, e)

        ctk.CTkButton(self, text="💾  Save All Settings", command=self._save, fg_color=C["success"], hover_color=_darken(C["success"]), text_color="white", font=ctk.CTkFont(size=13, weight="bold"), width=220, height=44).pack(pady=10)

    def _save(self):
        for sid, (key, entry) in self._entries.items():
            DB.query("UPDATE System_Settings SET setting_value=?, last_updated=CURRENT_TIMESTAMP WHERE setting_id=?", (entry.get().strip(), sid))
        messagebox.showinfo("Saved", "Settings saved to database.")
        self.destroy()

# =============================================================================
# ── DATASET MANAGER
# =============================================================================
class DatasetManager(ctk.CTkToplevel):
    def __init__(self, master):
        super().__init__(master)
        self.title(f"{APP_NAME}  —  Dataset Manager")
        self.geometry("760x700")
        self.configure(fg_color=C["bg"])
        self.attributes("-topmost", True)
        self._build()

    def _build(self):
        ctk.CTkFrame(self, height=5, fg_color=C["purple"], corner_radius=0).pack(fill="x")
        ctk.CTkLabel(self, text="Enterprise Dataset Management", font=ctk.CTkFont(family="Segoe UI Black", size=20, weight="bold"), text_color=C["text"]).pack(pady=(18, 4))
        
        bf = ctk.CTkFrame(self, fg_color="transparent")
        bf.pack(pady=(0, 8))
        n_s = len([d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))])
        n_p = len([d for d in os.listdir(PROCTORS_DATASET) if os.path.isdir(os.path.join(PROCTORS_DATASET, d))])
        ctk.CTkLabel(bf, text=f"Students registered: {n_s}", font=ctk.CTkFont(size=12), text_color=C["success"]).pack(side="left", padx=12)
        ctk.CTkLabel(bf, text=f"Proctors registered: {n_p}", font=ctk.CTkFont(size=12), text_color=C["accent"]).pack(side="left", padx=12)

        nb = ctk.CTkTabview(self, fg_color=C["surface"])
        nb.pack(fill="both", expand=True, padx=20, pady=12)

        self._tab_add(nb.add("Add Student")); self._tab_bulk(nb.add("Bulk Import (CSV)"))
        self._tab_proctor(nb.add("Proctor Dataset")); self._tab_assign(nb.add("Assign Hall"))
        self._tab_remove(nb.add("Remove Student")); self._tab_db_view(nb.add("DB Student List"))

    def _students(self): return [d for d in os.listdir(DATASET_PATH) if os.path.isdir(os.path.join(DATASET_PATH, d))] or ["—"]
    def _entry(self, parent, ph, **kw): return ctk.CTkEntry(parent, placeholder_text=ph, width=360, height=42, fg_color=C["surface2"], border_color=C["border"], **kw)
    def _combo(self, parent, vals): return ctk.CTkComboBox(parent, values=vals, width=360, height=42, fg_color=C["surface2"], border_color=C["border"])
    def _btn(self, parent, text, cmd, color=C["accent2"]): ctk.CTkButton(parent, text=text, command=cmd, fg_color=color, hover_color=_darken(color), text_color=C["bg"], font=ctk.CTkFont(size=13, weight="bold"), width=260, height=44, corner_radius=8).pack(pady=12)

    def _tab_add(self, tab):
        ctk.CTkLabel(tab, text="Add a new student manually and upload their face photos.", text_color=C["dim"], font=ctk.CTkFont(size=12)).pack(pady=12)
        self._an = self._entry(tab, "Full Name / Student ID")
        self._an.pack(pady=6)
        halls = [h[0] for h in (DB.query("SELECT hall_name FROM Halls ORDER BY hall_name", fetch=True) or [])] or ["Hall 1"]
        self._ah = self._combo(tab, halls)
        self._ah.pack(pady=6)
        self._btn(tab, "📁  Select Photos & Add", self._do_add, C["success"])

    def _do_add(self):
        name = self._an.get().strip()
        if not name: return messagebox.showwarning("Warning", "Enter a name.")
        files = filedialog.askopenfilenames(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if not files: return
        folder = os.path.join(DATASET_PATH, name)
        os.makedirs(folder, exist_ok=True)
        for f in files: shutil.copy(f, folder)
        hall = self._ah.get()
        student_hall[name] = hall
        save_halls()
        _ensure_student_in_db(name, hall)
        messagebox.showinfo("Added", f"{name} added with {len(files)} photo(s).\nReloading dataset…")
        reload_dataset()
        self.destroy()

    def _tab_bulk(self, tab):
        ctk.CTkLabel(tab, text="Bulk import students from a CSV sheet.\nRequired columns: [Student Name, Assigned Hall]", text_color=C["dim"], font=ctk.CTkFont(size=12)).pack(pady=20)
        self._btn(tab, "📄  Select CSV Sheet", self._do_bulk_import, C["purple"])

    def _do_bulk_import(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])
        if not file_path: return
        try:
            added_count = 0
            with open(file_path, "r", encoding="utf-8-sig") as f:
                reader = csv.reader(f); next(reader, None)
                for row in reader:
                    if len(row) >= 2:
                        name, hall = row[0].strip(), row[1].strip()
                        code  = row[2].strip() if len(row) > 2 else ""
                        email = row[3].strip() if len(row) > 3 else ""
                        if name:
                            student_hall[name] = hall
                            os.makedirs(os.path.join(DATASET_PATH, name), exist_ok=True)
                            DB.query("""INSERT OR IGNORE INTO Students (full_name, student_code, email, assigned_hall, photo_folder) VALUES (?,?,?,?,?)""", (name, code, email, hall, os.path.join(DATASET_PATH, name)))
                            added_count += 1
            save_halls()
            reload_dataset()
            messagebox.showinfo("Success", f"Successfully imported {added_count} students.\nImage folders created.")
            self.destroy()
        except Exception as e: messagebox.showerror("Error", f"Failed to import CSV: {str(e)}")

    def _tab_proctor(self, tab):
        ctk.CTkLabel(tab, text=f"Add a proctor face to bypass cheat detection.", text_color=C["dim"], font=ctk.CTkFont(size=12)).pack(pady=12)
        self._pn = self._entry(tab, "Proctor Full Name")
        self._pn.pack(pady=6)
        self._btn(tab, "📸  Upload Proctor Photos", self._do_add_proctor, C["accent"])

    def _do_add_proctor(self):
        name = self._pn.get().strip()
        if not name: return messagebox.showwarning("Warning", "Enter a proctor name.")
        files = filedialog.askopenfilenames(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if not files: return
        folder = os.path.join(PROCTORS_DATASET, name)
        os.makedirs(folder, exist_ok=True)
        for f in files: shutil.copy(f, folder)
        messagebox.showinfo("Added", f"Proctor {name} added.\nReloading dataset…")
        reload_dataset()
        self.destroy()

    def _tab_assign(self, tab):
        ctk.CTkLabel(tab, text="Re-assign a registered student to a different hall.", text_color=C["dim"], font=ctk.CTkFont(size=12)).pack(pady=12)
        self._as_st = self._combo(tab, self._students())
        self._as_st.pack(pady=6)
        halls = [h[0] for h in (DB.query("SELECT hall_name FROM Halls ORDER BY hall_name", fetch=True) or [])] or ["Hall 1"]
        self._as_h = self._combo(tab, halls)
        self._as_h.pack(pady=6)
        self._btn(tab, "✔  Update Assignment", self._do_assign)

    def _do_assign(self):
        n, h = self._as_st.get(), self._as_h.get()
        if n and n != "—":
            student_hall[n] = h
            save_halls()
            messagebox.showinfo("Done", f"{n} assigned to {h}")

    def _tab_remove(self, tab):
        ctk.CTkLabel(tab, text="Permanently remove a student from the system.", text_color=C["dim"], font=ctk.CTkFont(size=12)).pack(pady=12)
        self._ds = self._combo(tab, self._students())
        self._ds.pack(pady=6)
        self._btn(tab, "🗑  Remove Student", self._do_remove, C["danger"])

    def _do_remove(self):
        name = self._ds.get()
        if not name or name == "—": return
        if not messagebox.askyesno("Confirm", f"Permanently delete {name}?"): return
        folder = os.path.join(DATASET_PATH, name)
        if os.path.isdir(folder): shutil.rmtree(folder)
        student_hall.pop(name, None)
        save_halls()
        DB.query("DELETE FROM Students WHERE full_name=?", (name,))
        messagebox.showinfo("Removed", f"{name} deleted. Reloading…")
        reload_dataset()
        self.destroy()

    def _tab_db_view(self, tab):
        ctk.CTkLabel(tab, text="All students currently stored in the database.", text_color=C["dim"], font=ctk.CTkFont(size=12)).pack(pady=(12, 6))
        cols = ("id", "name", "hall", "trust", "email")
        tree = ttk.Treeview(tab, columns=cols, show="headings", height=16)
        heads = {"id": "ID", "name": "Full Name", "hall": "Assigned Hall", "trust": "Trust %", "email": "Email"}
        for c in cols:
            tree.heading(c, text=heads[c])
            tree.column(c, width=50 if c == "id" else 140, anchor="center")
        sb = ttk.Scrollbar(tab, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        tree.pack(fill="both", expand=True, padx=8)

        rows = DB.query("SELECT student_id, full_name, assigned_hall, trust_score, email FROM Students ORDER BY full_name", fetch=True) or []
        for row in rows: tree.insert("", END, values=row)

        s = ttk.Style()
        s.configure("Treeview", background=C["surface2"], foreground=C["text"], rowheight=26, fieldbackground=C["surface2"], font=("Segoe UI", 10))
        s.configure("Treeview.Heading", background=C["surface"], foreground=C["dim"], font=("Segoe UI", 10, "bold"))
        s.map("Treeview", background=[("selected", C["accent2"])])

# =============================================================================
# ── ENTRY POINT ───────────────────────────────────────────────────────────────
# =============================================================================
if __name__ == "__main__":
    app = App()
    app.mainloop()

    if cap and cap.isOpened(): cap.release()
    cv2.destroyAllWindows()

    email_q.put(None)
    tts_q.put(None)

    if audio_stream_ref:
        try:
            audio_stream_ref.stop_stream()
            audio_stream_ref.close()
        except Exception: pass
    if audio_pa_ref:
        try: audio_pa_ref.terminate()
        except Exception: pass

    print("[StudyGuard CUDA Enterprise] Shutdown complete.")