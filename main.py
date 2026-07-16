import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import os
import sys
import sqlite3
import threading
import time
from datetime import datetime
from PIL import Image, ImageTk, ImageDraw
from collections import defaultdict
from ultralytics import YOLO

# Config

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(APP_DIR, "best.pt")
DB_PATH = os.path.join(APP_DIR, "alerts.db")
SCREENSHOT_DIR = os.path.join(APP_DIR, "alerts", "screenshots")
ICON_PATH = os.path.join(APP_DIR, "app_icon.png")

# Ensure screenshot directory exists
os.makedirs(SCREENSHOT_DIR, exist_ok=True)
# Alert cooldown per track ID in seconds to avoid spamming

ALERT_COOLDOWN = 10

# Below this threshold, the person is shown as Normal
CHEATING_CONFIDENCE_THRESHOLD = 0.60

# Minimum detection confidence to show any box at all
MIN_DETECTION_CONFIDENCE = 0.40

# How many frames to skip between inferences
FRAME_SKIP = 2

# Inference image size
INFERENCE_SIZE = 640

# Colors for a Dark App
COLORS = {
    "bg_dark": "#0f0f1a",
    "bg_panel": "#1a1a2e",
    "bg_card": "#16213e",
    "bg_input": "#1e2a42",
    "accent_blue": "#3a7bd5",
    "accent_cyan": "#00d2ff",
    "accent_red": "#ff4757",
    "accent_green": "#2ed573",
    "accent_yellow": "#ffa502",
    "text_primary": "#e1e8f0",
    "text_secondary": "#8892b0",
    "text_muted": "#5a6270",
    "border": "#2a3a5c",
    "danger_bg": "#2d1b1b",
    "success_bg": "#1b2d1b",
    "warning_bg": "#2d2a1b",
}
# Database Manager SQLITE
class DatabaseManager:
    
    def __init__(self, db_path):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Create the alerts table if it doesn't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""CREATE TABLE IF NOT EXISTS alerts (id INTEGER PRIMARY KEY AUTOINCREMENT,timestamp TEXT NOT NULL,behavior TEXT NOT NULL,confidence REAL NOT NULL,screenshot_path TEXT NOT NULL,track_id INTEGER)""")
        conn.commit()
        conn.close()

    def insert_alert(self, timestamp, behavior, confidence, screenshot_path, track_id=None):
        """Insert a new cheating alert into the database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO alerts (timestamp, behavior, confidence, screenshot_path, track_id) VALUES (?, ?, ?, ?, ?)",
            (timestamp, behavior, confidence, screenshot_path, track_id),
        )
        conn.commit()
        conn.close()

    def get_all_alerts(self):
        """Retrieve all alerts ordered by most recent first."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT id, timestamp, behavior, confidence, screenshot_path, track_id FROM alerts ORDER BY id DESC")
        rows = cursor.fetchall()
        conn.close()
        return rows

    def get_alert_count(self):
        """Get total number of alerts."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM alerts")
        count = cursor.fetchone()[0]
        conn.close()
        return count

    def clear_all(self):
        """Clear all alerts from the database and reset ID counter."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM alerts")
        # Reset the auto-increment counter
        try:
            cursor.execute("DELETE FROM sqlite_sequence WHERE name='alerts'")
        except sqlite3.OperationalError:
            pass  # Ignore if sqlite_sequence doesn't exist yet
        conn.commit()
        conn.close()


# Main App
class CheatingDetectorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Cheating Detection System")
        self.root.geometry("1400x850")
        self.root.minsize(1200, 700)
        self.root.configure(bg=COLORS["bg_dark"])

        # Set app icon
        try:
            if os.path.exists(ICON_PATH):
                icon_img = ImageTk.PhotoImage(Image.open(ICON_PATH).resize((64, 64)))
                self.root.iconphoto(True, icon_img)
                self._icon_ref = icon_img  # prevent garbage collection
        except Exception:
            pass

        self.model = None
        self.video_path = None
        self.cap = None
        self.is_playing = False
        self.is_paused = False
        self.processing_thread = None
        self.alert_cooldowns = defaultdict(float)
        self.total_session_alerts = 0
        self.current_frame_number = 0
        self.total_frames = 0

        # Map model class names to friendly labels
        # Will be populated after model loads
        self.cheating_class_ids = set()
        self.normal_class_ids = set()

        # Database
        self.db = DatabaseManager(DB_PATH)

        # Build the UI
        self._build_ui()

        # Load model in background
        self._load_model()

        # Populate alert history from database
        self._refresh_alert_history()

    
    # UI
    def _build_ui(self):

        # ── Top Bar ──
        top_bar = tk.Frame(self.root, bg=COLORS["bg_panel"], height=60)
        top_bar.pack(fill=tk.X, padx=0, pady=0)
        top_bar.pack_propagate(False)

        # App title
        title_frame = tk.Frame(top_bar, bg=COLORS["bg_panel"])
        title_frame.pack(side=tk.LEFT, padx=20, pady=10)

        # icon with title
        try:
            icon_trans_path = os.path.join(APP_DIR, "app_icon_transparent.png")
            if os.path.exists(icon_trans_path):
                img = Image.open(icon_trans_path).resize((48, 48), Image.LANCZOS)
                self.title_icon = ImageTk.PhotoImage(img)
                tk.Label(title_frame, image=self.title_icon, bg=COLORS["bg_panel"]).pack(side=tk.LEFT, padx=(0, 10))
        except Exception:
            pass

        tk.Label(title_frame, text="Cheating Detection System",font=("Segoe UI", 18, "bold"),fg=COLORS["accent_cyan"], bg=COLORS["bg_panel"],).pack(side=tk.LEFT)

        tk.Label(title_frame, text="  •  YOLO11m + BotSORT Tracking",font=("Segoe UI", 10),fg=COLORS["text_secondary"], bg=COLORS["bg_panel"],).pack(side=tk.LEFT, padx=(10, 0))

        # Buttons
        btn_frame = tk.Frame(top_bar, bg=COLORS["bg_panel"])
        btn_frame.pack(side=tk.RIGHT, padx=20, pady=10)

        self.btn_upload = tk.Button(
            btn_frame, text="📂 Upload Video", font=("Segoe UI", 11, "bold"),
            fg="white", bg=COLORS["accent_blue"], activebackground="#2a5fa5",
            relief=tk.FLAT, padx=20, pady=6, cursor="hand2",
            command=self._upload_video,
        )
        self.btn_upload.pack(side=tk.LEFT, padx=5)

        self.btn_play = tk.Button(
            btn_frame, text="▶ Play", font=("Segoe UI", 11, "bold"),
            fg="white", bg=COLORS["accent_green"], activebackground="#1ea55a",
            relief=tk.FLAT, padx=20, pady=6, cursor="hand2",
            command=self._play_video, state=tk.DISABLED,
        )
        self.btn_play.pack(side=tk.LEFT, padx=5)

        self.btn_pause = tk.Button(
            btn_frame, text="⏸ Pause", font=("Segoe UI", 11, "bold"),
            fg="white", bg=COLORS["accent_yellow"], activebackground="#d48f02",
            relief=tk.FLAT, padx=20, pady=6, cursor="hand2",
            command=self._pause_video, state=tk.DISABLED,
        )
        self.btn_pause.pack(side=tk.LEFT, padx=5)

        self.btn_stop = tk.Button(
            btn_frame, text="⏹ Stop", font=("Segoe UI", 11, "bold"),
            fg="white", bg=COLORS["accent_red"], activebackground="#cc3344",
            relief=tk.FLAT, padx=20, pady=6, cursor="hand2",
            command=self._stop_video, state=tk.DISABLED,
        )
        self.btn_stop.pack(side=tk.LEFT, padx=5)

        # Status bar under top
        self.status_bar = tk.Frame(self.root, bg=COLORS["bg_card"], height=35)
        self.status_bar.pack(fill=tk.X)
        self.status_bar.pack_propagate(False)

        self.lbl_model_status = tk.Label(
            self.status_bar, text="⏳ Loading model...",
            font=("Segoe UI", 9), fg=COLORS["accent_yellow"], bg=COLORS["bg_card"],
        )
        self.lbl_model_status.pack(side=tk.LEFT, padx=15)

        self.lbl_video_status = tk.Label(
            self.status_bar, text="📹 No video loaded",
            font=("Segoe UI", 9), fg=COLORS["text_secondary"], bg=COLORS["bg_card"],
        )
        self.lbl_video_status.pack(side=tk.LEFT, padx=15)

        self.lbl_fps = tk.Label(
            self.status_bar, text="",
            font=("Segoe UI", 9), fg=COLORS["text_muted"], bg=COLORS["bg_card"],
        )
        self.lbl_fps.pack(side=tk.RIGHT, padx=15)

        self.lbl_alert_count = tk.Label(
            self.status_bar, text=f"🔔 Alerts: {self.db.get_alert_count()}",
            font=("Segoe UI", 9, "bold"), fg=COLORS["accent_red"], bg=COLORS["bg_card"],
        )
        self.lbl_alert_count.pack(side=tk.RIGHT, padx=15)

        #Main Content Area
        main_area = tk.Frame(self.root, bg=COLORS["bg_dark"])
        main_area.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # Left: Video place
        video_frame = tk.Frame(main_area, bg=COLORS["bg_panel"], bd=0)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        video_header = tk.Frame(video_frame, bg=COLORS["bg_panel"])
        video_header.pack(fill=tk.X, padx=15, pady=(10, 5))
        tk.Label(
            video_header, text="📹 Video Feed",
            font=("Segoe UI", 13, "bold"), fg=COLORS["text_primary"], bg=COLORS["bg_panel"],
        ).pack(side=tk.LEFT)

        self.lbl_frame_info = tk.Label(
            video_header, text="",
            font=("Segoe UI", 9), fg=COLORS["text_muted"], bg=COLORS["bg_panel"],
        )
        self.lbl_frame_info.pack(side=tk.RIGHT)

        # Video canvas
        self.video_canvas = tk.Label(
            video_frame, bg=COLORS["bg_dark"],
            relief=tk.FLAT, bd=0,
        )
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # Placeholder text for video canvas
        self.video_canvas.configure(
            text="📂 Upload a video to begin\n\nSupports: MP4, AVI, MKV, MOV",
            font=("Segoe UI", 14),
            fg=COLORS["text_secondary"],
            compound=tk.CENTER,
        )

        # Right: Live alerts panel
        alerts_panel = tk.Frame(main_area, bg=COLORS["bg_panel"], width=350)
        alerts_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))
        alerts_panel.pack_propagate(False)

        alerts_header = tk.Frame(alerts_panel, bg=COLORS["bg_panel"])
        alerts_header.pack(fill=tk.X, padx=15, pady=(10, 5))
        tk.Label(
            alerts_header, text="🔔 Live Alerts",
            font=("Segoe UI", 13, "bold"), fg=COLORS["accent_red"], bg=COLORS["bg_panel"],
        ).pack(side=tk.LEFT)

        self.lbl_session_alerts = tk.Label(
            alerts_header, text="Session: 0",
            font=("Segoe UI", 9), fg=COLORS["text_muted"], bg=COLORS["bg_panel"],
        )
        self.lbl_session_alerts.pack(side=tk.RIGHT)

        # Scrollable alerts area
        alerts_container = tk.Frame(alerts_panel, bg=COLORS["bg_panel"])
        alerts_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        self.alerts_scroll_canvas = tk.Canvas(
            alerts_container, bg=COLORS["bg_panel"],
            highlightthickness=0, bd=0,
        )
        alerts_scrollbar = ttk.Scrollbar(
            alerts_container, orient=tk.VERTICAL,
            command=self.alerts_scroll_canvas.yview,
        )
        self.alerts_inner_frame = tk.Frame(self.alerts_scroll_canvas, bg=COLORS["bg_panel"])

        self.alerts_inner_frame.bind(
            "<Configure>",
            lambda e: self.alerts_scroll_canvas.configure(scrollregion=self.alerts_scroll_canvas.bbox("all")),
        )
        self.alerts_scroll_canvas.create_window((0, 0), window=self.alerts_inner_frame, anchor="nw")
        self.alerts_scroll_canvas.configure(yscrollcommand=alerts_scrollbar.set)

        self.alerts_scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        alerts_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        #Bottom:Alert History
        history_frame = tk.Frame(self.root, bg=COLORS["bg_panel"], height=220)
        history_frame.pack(fill=tk.X, padx=10, pady=(5, 10))
        history_frame.pack_propagate(False)

        history_header = tk.Frame(history_frame, bg=COLORS["bg_panel"])
        history_header.pack(fill=tk.X, padx=15, pady=(10, 5))

        tk.Label(
            history_header, text="📊 Alert History",
            font=("Segoe UI", 13, "bold"), fg=COLORS["text_primary"], bg=COLORS["bg_panel"],
        ).pack(side=tk.LEFT)

        btn_view_ss = tk.Button(
            history_header, text="🖼 View Screenshot", font=("Segoe UI", 9, "bold"),
            fg="white", bg=COLORS["accent_blue"], relief=tk.FLAT,
            padx=12, pady=3, cursor="hand2",
            command=self._view_screenshot,
        )
        btn_view_ss.pack(side=tk.RIGHT, padx=5)

        btn_refresh = tk.Button(
            history_header, text="🔄 Refresh", font=("Segoe UI", 9),
            fg=COLORS["text_primary"], bg=COLORS["bg_input"], relief=tk.FLAT,
            padx=12, pady=3, cursor="hand2",
            command=self._refresh_alert_history,
        )
        btn_refresh.pack(side=tk.RIGHT, padx=5)

        btn_clear = tk.Button(
            history_header, text="🗑 Clear All", font=("Segoe UI", 9),
            fg=COLORS["accent_red"], bg=COLORS["bg_input"], relief=tk.FLAT,
            padx=12, pady=3, cursor="hand2",
            command=self._clear_history,
        )
        btn_clear.pack(side=tk.RIGHT, padx=5)

        # Treeview for history table
        tree_frame = tk.Frame(history_frame, bg=COLORS["bg_panel"])
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=(0, 10))

        # Style the treeview
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Dark.Treeview",
            background=COLORS["bg_card"],
            foreground=COLORS["text_primary"],
            fieldbackground=COLORS["bg_card"],
            borderwidth=0,
            font=("Segoe UI", 10),
            rowheight=28,
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=COLORS["bg_input"],
            foreground=COLORS["accent_cyan"],
            font=("Segoe UI", 10, "bold"),
            borderwidth=0,
        )
        style.map(
            "Dark.Treeview",
            background=[("selected", COLORS["accent_blue"])],
            foreground=[("selected", "white")],
        )

        columns = ("id", "time", "behavior", "confidence", "screenshot", "track_id")
        self.history_tree = ttk.Treeview(
            tree_frame, columns=columns, show="headings",
            style="Dark.Treeview", selectmode="browse",
        )

        self.history_tree.heading("id", text="ID")
        self.history_tree.heading("time", text="Date / Time")
        self.history_tree.heading("behavior", text="Behavior")
        self.history_tree.heading("confidence", text="Confidence")
        self.history_tree.heading("screenshot", text="Screenshot Path")
        self.history_tree.heading("track_id", text="Student ID")

        self.history_tree.column("id", width=40, anchor=tk.CENTER)
        self.history_tree.column("time", width=160, anchor=tk.CENTER)
        self.history_tree.column("behavior", width=150, anchor=tk.CENTER)
        self.history_tree.column("confidence", width=100, anchor=tk.CENTER)
        self.history_tree.column("screenshot", width=300, anchor=tk.W)
        self.history_tree.column("track_id", width=90, anchor=tk.CENTER)

        tree_scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.history_tree.yview)
        self.history_tree.configure(yscrollcommand=tree_scroll.set)

        self.history_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)


    # yolo11 Model Loading
    def _load_model(self):
        
        def _load():
            try:
                if not os.path.exists(MODEL_PATH):
                    self.root.after(0, lambda: self.lbl_model_status.configure(
                        text=f"❌ Model not found: {MODEL_PATH}", fg=COLORS["accent_red"],
                    ))
                    return

                self.model = YOLO(MODEL_PATH)

                # Identify which class IDs are cheating vs normal
                for cls_id, cls_name in self.model.names.items():
                    name_lower = cls_name.lower().strip().replace("_", " ").replace("-", " ")
                    if "cheat" in name_lower and "no" not in name_lower:
                        self.cheating_class_ids.add(cls_id)
                    else:
                        self.normal_class_ids.add(cls_id)

                class_names = ", ".join(self.model.names.values())
                self.root.after(0, lambda: self.lbl_model_status.configure(
                    text=f"✅ Model loaded Classes: {class_names}",
                    fg=COLORS["accent_green"],
                ))

            except Exception as e:
                self.root.after(0, lambda: self.lbl_model_status.configure(
                    text=f"❌ Model error: {str(e)[:80]}", fg=COLORS["accent_red"],
                ))

        threading.Thread(target=_load, daemon=True).start()

    # Video Controls
    def _upload_video(self):
      
        path = filedialog.askopenfilename(
            title="Select Exam Video",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mkv *.mov *.wmv *.flv"),
                ("All Files", "*.*"),
            ],
        )
        if path:
            self.video_path = path
            filename = os.path.basename(path)
            self.lbl_video_status.configure(
                text=f"📹 Loaded: {filename}", fg=COLORS["accent_green"],
            )
            self.btn_play.configure(state=tk.NORMAL)
            self.total_session_alerts = 0
            self.lbl_session_alerts.configure(text="Session: 0")

    def _play_video(self):
        
        if self.model is None:
            messagebox.showerror("Error", "Model is not loaded yet. Please wait.")
            return

        if self.video_path is None:
            messagebox.showerror("Error", "No video file selected.")
            return

        if self.is_paused:
            self.is_paused = False
            self.btn_pause.configure(text="⏸ Pause")
            return

        if self.is_playing:
            return

        self.is_playing = True
        self.is_paused = False
        self.alert_cooldowns.clear()

        self.btn_play.configure(state=tk.DISABLED)
        self.btn_pause.configure(state=tk.NORMAL)
        self.btn_stop.configure(state=tk.NORMAL)
        self.btn_upload.configure(state=tk.DISABLED)

        self.processing_thread = threading.Thread(target=self._process_video, daemon=True)
        self.processing_thread.start()

    def _pause_video(self):
        """Toggle pause/resume."""
        if self.is_playing:
            self.is_paused = not self.is_paused
            if self.is_paused:
                self.btn_pause.configure(text="▶ Resume")
            else:
                self.btn_pause.configure(text="⏸ Pause")

    def _stop_video(self):
        """Stop video processing."""
        self.is_playing = False
        self.is_paused = False

        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.btn_play.configure(state=tk.NORMAL)
        self.btn_pause.configure(state=tk.DISABLED, text="⏸ Pause")
        self.btn_stop.configure(state=tk.DISABLED)
        self.btn_upload.configure(state=tk.NORMAL)
        self.lbl_fps.configure(text="")
        self.lbl_frame_info.configure(text="")

        # Reset video canvas
        self.video_canvas.configure(
            image="", text="⏹ Video stopped\n\nUpload another video or replay",
            fg=COLORS["text_secondary"],
        )

   
    # Video Processing Loop
    def _process_video(self):
        
        self.cap = cv2.VideoCapture(self.video_path)
        if not self.cap.isOpened():
            self.root.after(0, lambda: messagebox.showerror("Error", "Could not open video file."))
            self.root.after(0, self._stop_video)
            return
        
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.current_frame_number = 0
        last_annotated_frame = None

        while self.is_playing:
            if self.is_paused:
                time.sleep(0.05)
                continue

            start_time = time.time()

            ret, frame = self.cap.read()
            if not ret:
                # Video ended
                self.root.after(0, self._stop_video)
                self.root.after(0, lambda: messagebox.showinfo(
                    "Done", f"Video processing complete!\n\nTotal alerts this session: {self.total_session_alerts}"
                ))
                break

            self.current_frame_number += 1

            # Skip frameس
            if self.current_frame_number % FRAME_SKIP != 0:
                # Show last annotated frame or raw frame
                if last_annotated_frame is not None:
                    self._display_frame(last_annotated_frame)
                else:
                    self._display_frame(frame)
                continue

            # Run YOLO tracking with smaller image size for speed
            try:
                results = self.model.track(
                    frame, persist=True, tracker="botsort.yaml",
                    verbose=False, conf=MIN_DETECTION_CONFIDENCE,
                    iou=0.5, imgsz=INFERENCE_SIZE,
                )
            except Exception:
                results = self.model.track(
                    frame, persist=True, tracker="bytetrack.yaml",
                    verbose=False, conf=MIN_DETECTION_CONFIDENCE,
                    iou=0.5, imgsz=INFERENCE_SIZE,
                )

            # Process results and draw boxes
            annotated_frame = frame.copy()
            current_time = time.time()

            if results and results[0].boxes is not None:
                boxes = results[0].boxes

                best_per_track = {}  # track_key(index, conf, cls_id)
                for i in range(len(boxes)):
                    conf = float(boxes.conf[i])
                    cls_id = int(boxes.cls[i])
                    track_id = None
                    if boxes.id is not None:
                        track_id = int(boxes.id[i])

                    # Use track_id as key, or box position hash if no track
                    if track_id is not None:
                        track_key = track_id
                    else:
                        x1, y1, x2, y2 = map(int, boxes.xyxy[i])
                        track_key = f"pos_{(x1+x2)//2}_{(y1+y2)//2}"

                    if track_key not in best_per_track:
                        best_per_track[track_key] = (i, conf, cls_id)
                    else:
                        curr_i, curr_conf, curr_cls = best_per_track[track_key]
                        # Prioritize cheating class (0) over normal (1)
                        if cls_id == 0 and curr_cls == 1:
                            best_per_track[track_key] = (i, conf, cls_id)
                        elif cls_id == curr_cls and conf > curr_conf:
                            best_per_track[track_key] = (i, conf, cls_id)

                alerts_to_trigger = []

                # Draw only the best detection per person
                for track_key, (i, conf, cls_id) in best_per_track.items():
                    x1, y1, x2, y2 = map(int, boxes.xyxy[i])
                    track_id = None
                    if boxes.id is not None:
                        track_id = int(boxes.id[i])

                    # Class 0 = cheating, Class 1 = no_cheating
                    is_cheating = (cls_id == 0) and (conf >= CHEATING_CONFIDENCE_THRESHOLD)

                    if is_cheating:
                        # RED box for cheating
                        color = (0, 0, 255)  # RGB red
                        display_label = "Cheating"
                        label_bg = (0, 0, 200)
                    else:
                        # GREEN box for normal
                        color = (0, 255, 0)  # RGB green
                        display_label = "Normal"
                        label_bg = (0, 180, 0)

                    # Build label text
                    id_text = f" #{track_id}" if track_id is not None else ""
                    label = f"{display_label}{id_text} {conf:.0%}"

                    # Draw bounding box
                    thickness = 3 if is_cheating else 2
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)

                    # Draw label background
                    font_scale = 0.6
                    font_thickness = 2
                    (lw, lh), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness,
                    )
                    cv2.rectangle(
                        annotated_frame,
                        (x1, y1 - lh - baseline - 10),
                        (x1 + lw + 10, y1),
                        label_bg, -1,
                    )
                    cv2.putText(
                        annotated_frame, label,
                        (x1 + 5, y1 - baseline - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness,
                    )

                    #Cheating Alert LogiC
                    if is_cheating:
                        cooldown_key = track_id if track_id is not None else f"no_id_{cls_id}"
                        last_alert = self.alert_cooldowns.get(cooldown_key, 0)

                        if current_time - last_alert > ALERT_COOLDOWN:
                            self.alert_cooldowns[cooldown_key] = current_time
                            alerts_to_trigger.append((conf, track_id, display_label))
                
                # Trigger alerts after all boxes are drawn so the screenshot shows everything
                for conf, track_id, display_label in alerts_to_trigger:
                    self._trigger_alert(annotated_frame, conf, track_id, display_label)

            # Cache this frame for skipped frames
            last_annotated_frame = annotated_frame

            # Display frame
            self._display_frame(annotated_frame)

            # Update FPS and frame info
            elapsed = time.time() - start_time
            fps = 1.0 / elapsed if elapsed > 0 else 0
            self.root.after(0, lambda f=fps: self.lbl_fps.configure(
                text=f"⚡ {f:.1f} FPS",
            ))
            self.root.after(0, lambda: self.lbl_frame_info.configure(
                text=f"Frame {self.current_frame_number}/{self.total_frames}",
            ))

        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _display_frame(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)

        # Get canvas size for scaling
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()

        if canvas_width > 1 and canvas_height > 1:
            # Scale to fit while maintaining aspect ratio
            img_w, img_h = pil_image.size
            ratio = min(canvas_width / img_w, canvas_height / img_h)
            new_w = int(img_w * ratio)
            new_h = int(img_h * ratio)
            pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)

        photo = ImageTk.PhotoImage(pil_image)

        # Update canvas on the main thread
        def _update():
            self.video_canvas.configure(image=photo, text="")
            self.video_canvas._photo = photo  # prevent garbage collection

        self.root.after(0, _update)

   
    #Alert System
    def _trigger_alert(self, frame, confidence, track_id, behavior):
        
        now = datetime.now()
        timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")
        file_timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")

        # Save screenshot
        id_suffix = f"_ID{track_id}" if track_id is not None else ""
        screenshot_name = f"alert_{file_timestamp}{id_suffix}.jpg"
        screenshot_path = os.path.join(SCREENSHOT_DIR, screenshot_name)
        cv2.imwrite(screenshot_path, frame)

        # Insert into database
        self.db.insert_alert(
            timestamp=timestamp_str,
            behavior=f"{behavior} Detected",
            confidence=round(confidence, 4),
            screenshot_path=screenshot_path,
            track_id=track_id,
        )

        # Update counters
        self.total_session_alerts += 1

        # Schedule UI updates on main thread
        self.root.after(0, lambda: self._show_live_alert(timestamp_str, behavior, confidence, track_id))
        self.root.after(0, self._refresh_alert_history)
        self.root.after(0, lambda: self.lbl_session_alerts.configure(
            text=f"Session: {self.total_session_alerts}",
        ))
        self.root.after(0, lambda: self.lbl_alert_count.configure(
            text=f"🔔 Alerts: {self.db.get_alert_count()}",
        ))

    def _show_live_alert(self, timestamp, behavior, confidence, track_id):
        """Add a real-time notification card to the live alerts panel."""
        # Create alert card
        card = tk.Frame(
            self.alerts_inner_frame,
            bg=COLORS["danger_bg"],
            highlightbackground=COLORS["accent_red"],
            highlightthickness=1,
            padx=10, pady=8,
        )
        card.pack(fill=tk.X, padx=5, pady=3, anchor="n")

        # Time
        time_short = timestamp.split(" ")[1] if " " in timestamp else timestamp
        tk.Label(
            card, text=f"⚠️  {time_short}",
            font=("Segoe UI", 10, "bold"),
            fg=COLORS["accent_red"], bg=COLORS["danger_bg"],
        ).pack(anchor="w")

        # Details
        id_text = f"Student #{track_id}" if track_id else "Unknown"
        tk.Label(
            card, text=f"{behavior} — {confidence:.0%} confidence",
            font=("Segoe UI", 9),
            fg=COLORS["text_primary"], bg=COLORS["danger_bg"],
        ).pack(anchor="w")

        tk.Label(
            card, text=f"{id_text} • Screenshot saved ✅",
            font=("Segoe UI", 8),
            fg=COLORS["text_secondary"], bg=COLORS["danger_bg"],
        ).pack(anchor="w")

        # Auto-scroll to bottom
        self.alerts_scroll_canvas.update_idletasks()
        self.alerts_scroll_canvas.yview_moveto(1.0)

        # Keep only the last 50 notifications to prevent memory issues
        children = self.alerts_inner_frame.winfo_children()
        if len(children) > 50:
            children[0].destroy()

    # Alert History
  
    def _refresh_alert_history(self):
        
        # Clear existing items
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)

        # Load from database
        alerts = self.db.get_all_alerts()
        for alert in alerts:
            alert_id, timestamp, behavior, confidence, screenshot_path, track_id = alert
            # Shorten path for display
            short_path = os.path.basename(screenshot_path) if screenshot_path else ""
            self.history_tree.insert("", tk.END, values=(
                alert_id,
                timestamp,
                behavior,
                f"{confidence:.1%}",
                short_path,
                f"#{track_id}" if track_id else "N/A",
            ))

        # Update count label
        self.lbl_alert_count.configure(text=f"🔔 Alerts: {self.db.get_alert_count()}")
     #SCREEN SHOT VIEWER
    def _view_screenshot(self):
        
        selected = self.history_tree.selection()
        if not selected:
            messagebox.showinfo("Info", "Please select an alert from the history table first.")
            return
        item = self.history_tree.item(selected[0])
        values = item["values"]
        alert_id = values[0]

        # Get full path from database
        alerts = self.db.get_all_alerts()
        screenshot_path = None
        for alert in alerts:
            if alert[0] == alert_id:
                screenshot_path = alert[4]
                break

        if screenshot_path and os.path.exists(screenshot_path):
            self._open_screenshot_viewer(screenshot_path, values)
        else:
            messagebox.showerror("Error", f"Screenshot file not found:\n{screenshot_path}")

    def _open_screenshot_viewer(self, image_path, alert_info):
        
        viewer = tk.Toplevel(self.root)
        viewer.title(f"🖼 Screenshot — Alert #{alert_info[0]}")
        viewer.geometry("900x650")
        viewer.configure(bg=COLORS["bg_dark"])

        try:
            if os.path.exists(ICON_PATH):
                icon_img = ImageTk.PhotoImage(Image.open(ICON_PATH).resize((64, 64)))
                viewer.iconphoto(True, icon_img)
                viewer._icon_ref = icon_img
        except Exception:
            pass

        # Info bar
        info_frame = tk.Frame(viewer, bg=COLORS["bg_panel"], padx=15, pady=10)
        info_frame.pack(fill=tk.X)

        tk.Label(
            info_frame,
            text=f"Alert #{alert_info[0]}  •  {alert_info[1]}  •  {alert_info[2]}  •  {alert_info[3]}  •  {alert_info[5]}",
            font=("Segoe UI", 11, "bold"),
            fg=COLORS["accent_red"], bg=COLORS["bg_panel"],
        ).pack(side=tk.LEFT)

        # Image
        try:
            img = Image.open(image_path)
            # Scale to fit
            max_w, max_h = 880, 560
            img.thumbnail((max_w, max_h), Image.LANCZOS)
            photo = ImageTk.PhotoImage(img)

            img_label = tk.Label(viewer, image=photo, bg=COLORS["bg_dark"])
            img_label.image = photo
            img_label.pack(expand=True, pady=10)
        except Exception as e:
            tk.Label(
                viewer, text=f"Error loading image:\n{e}",
                fg=COLORS["accent_red"], bg=COLORS["bg_dark"],
                font=("Segoe UI", 12),
            ).pack(expand=True)

    def _clear_history(self):
       
        if messagebox.askyesno("Confirm", "Are you sure you want to delete ALL alert records?\n\n(Screenshots will NOT be deleted)"):
            self.db.clear_all()
            self._refresh_alert_history()
            self.total_session_alerts = 0
            self.lbl_session_alerts.configure(text="Session: 0")

            # Clear live alerts panel
            for child in self.alerts_inner_frame.winfo_children():
                child.destroy()

    # Cleanup
    def on_close(self):
        """Handle window close event."""
        self.is_playing = False
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


#Main Entry Point
if __name__ == "__main__":
    root = tk.Tk()
    app = CheatingDetectorApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
