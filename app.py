"""
RAQABA | رقابة
Smart Occupancy & Evacuation Monitoring System
"""

import os, time, threading
from datetime import datetime
from functools import wraps

import cv2
import numpy as np
from flask import (Flask, Response, jsonify, redirect,
                   render_template, request, session, url_for)

app = Flask(__name__)
app.secret_key = "raqaba_2026_secret"
app.permanent_session_lifetime = 86400

BASE_DIR   = os.path.dirname(__file__)
VIDEO_PATH = os.path.join(BASE_DIR, "videos", "demo.mp4")
CAPACITY   = 200

# خط العد — عمودي في منتصف الشاشة (مناسب لكاميرا جانبية)
# الشخص يعبر من اليمين لليسار = exit ، من اليسار لليمين = entry
LINE_RATIO = 0.5   # 50% من عرض الفيديو

USERS = {
    "admin": {"pin": "1234", "role": "admin", "name": "", "phone": ""},
    "staff": {"pin": "1234", "role": "staff", "name": "", "phone": ""},
}

staff_db = [
    {"name": "Sara AlOtaibi",  "id": "20001", "phone": "0511111111"},
    {"name": "Khalid Mansour", "id": "20002", "phone": "0522222222"},
    {"name": "Noura AlHarbi",  "id": "20003", "phone": "0533333333"},
]

system_state = {"entries": 0, "exits": 0, "emergency": False, "camera_active": False}
state_lock    = threading.Lock()
failed_logins = {}

# ── YOLO ──────────────────────────────────────────────────
try:
    from ultralytics import YOLO
    _yolo  = YOLO("yolov8n.pt")
    YOLO_OK = True
    print("[RAQABA] YOLOv8n ready ✓")
except Exception as e:
    YOLO_OK = False
    print(f"[RAQABA] YOLO unavailable, using motion fallback ({e})")

def detect(frame, bg_sub):
    if YOLO_OK:
        res = _yolo(frame, verbose=False, classes=[0])[0]
        return [(int(b.xyxy[0][0]), int(b.xyxy[0][1]),
                 int(b.xyxy[0][2]), int(b.xyxy[0][3]),
                 float(b.conf[0]))
                for b in res.boxes if float(b.conf[0]) > 0.30]
    fg = bg_sub.apply(frame)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN,
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
    cnts,_ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 800: continue
        x,y,w,h = cv2.boundingRect(c)
        if h/max(w,1) > 0.4:
            boxes.append((x,y,x+w,y+h, min(area/5000,0.99)))
    return boxes

# ── Tracker ───────────────────────────────────────────────
class Tracker:
    def __init__(self):
        self.tracks  = {}
        self.counted = {}
        self._nid    = 0

    def reset(self):
        self.tracks.clear(); self.counted.clear(); self._nid = 0

    def update(self, boxes, line_x):
        new_tracks  = {}
        used        = set()
        new_in = new_out = 0

        for (x1,y1,x2,y2,conf) in boxes:
            cx = (x1+x2)/2; cy = (y1+y2)/2
            best_id, best_d = None, 100
            for tid, tr in self.tracks.items():
                if tid in used: continue
                d = abs(tr["cx"]-cx) + abs(tr["cy"]-cy)*0.4
                if d < best_d: best_d,best_id = d,tid
            if best_id is None:
                best_id = self._nid; self._nid += 1
                self.tracks[best_id]  = {"cx":cx,"cy":cy,"side":None}
                self.counted[best_id] = False
            used.add(best_id)

            old_side = self.tracks[best_id]["side"]
            new_side = "left" if cx < line_x else "right"

            if old_side and old_side != new_side and not self.counted[best_id]:
                self.counted[best_id] = True
                if new_side == "left":   # يتجه لليسار = خروج
                    new_out += 1
                else:                    # يتجه لليمين = دخول
                    new_in  += 1

            new_tracks[best_id] = {"cx":cx,"cy":cy,"side":new_side,
                                   "box":(x1,y1,x2,y2),"conf":conf}
        self.tracks = new_tracks
        return new_in, new_out

    def annotate(self, frame):
        for tid, tr in self.tracks.items():
            x1,y1,x2,y2 = tr["box"]
            color = (60,220,80) if tr["side"]=="right" else (80,140,255)
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame, f"P{tid} {tr['conf']:.0%}",
                        (x1, max(y1-6,12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

# ── Video thread ──────────────────────────────────────────
_jpeg_lock   = threading.Lock()
_latest_jpeg = b""

def video_loop():
    global _latest_jpeg
    bg_sub  = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=40)
    tracker = Tracker()

    while True:
        cap = cv2.VideoCapture(VIDEO_PATH)
        if not cap.isOpened():
            print("[RAQABA] Cannot open video, retrying in 3 s …")
            time.sleep(3); continue

        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        LINE_X = int(W * LINE_RATIO)

        with state_lock:
            system_state["entries"]       = 0
            system_state["exits"]         = 0
            system_state["camera_active"] = True
        tracker.reset()
        bg_sub = cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=40)

        while True:
            ok, frame = cap.read()
            if not ok: break

            boxes = detect(frame, bg_sub)
            new_in, new_out = tracker.update(boxes, LINE_X)

            if new_in or new_out:
                with state_lock:
                    system_state["entries"] += new_in
                    system_state["exits"]   += new_out

            tracker.annotate(frame)

            # خط العد العمودي
            cv2.line(frame,(LINE_X,0),(LINE_X,H),(255,220,0),2)
            cv2.putText(frame,"IN →",(LINE_X+6,30),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(60,220,80),2,cv2.LINE_AA)
            cv2.putText(frame,"← OUT",(LINE_X-80,30),
                        cv2.FONT_HERSHEY_SIMPLEX,0.6,(80,140,255),2,cv2.LINE_AA)

            with state_lock:
                ent = system_state["entries"]
                ex  = system_state["exits"]
                em  = system_state["emergency"]

            occ = ent - ex
            # HUD
            cv2.rectangle(frame,(0,H-42),(W,H),(20,22,28),-1)
            cv2.line(frame,(0,H-42),(W,H-42),(50,52,62),1)
            cv2.putText(frame,f"ENTRIES: {ent}",(10,H-22),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,(60,220,80),1,cv2.LINE_AA)
            cv2.putText(frame,f"EXITS: {ex}",(180,H-22),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,(80,140,255),1,cv2.LINE_AA)
            cv2.putText(frame,f"OCCUPANCY: {occ}",(320,H-22),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,(235,235,235),1,cv2.LINE_AA)
            if em:
                cv2.putText(frame,"!! EMERGENCY !!",(W-200,H-22),
                            cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,255),2,cv2.LINE_AA)

            _, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY,82])
            with _jpeg_lock:
                _latest_jpeg = jpeg.tobytes()

            time.sleep(1/25)

        cap.release()
        time.sleep(0.2)

def stream_frames():
    while True:
        with _jpeg_lock: frame = _latest_jpeg
        if frame:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        time.sleep(1/25)

# ── Auth ──────────────────────────────────────────────────
def login_required(fn):
    @wraps(fn)
    def w(*a,**k):
        if "uid" not in session: return redirect(url_for("login_page"))
        return fn(*a,**k)
    return w

def admin_required(fn):
    @wraps(fn)
    def w(*a,**k):
        if session.get("role") != "admin":
            return jsonify({"error":"Admin only"}), 403
        return fn(*a,**k)
    return w

# ── Routes ────────────────────────────────────────────────
@app.route("/")
def index():
    return redirect(url_for("dashboard") if "uid" in session else url_for("login_page"))

@app.route("/login", methods=["GET"])
def login_page():
    return render_template("login.html")

@app.route("/login", methods=["POST"])
def login_post():
    data = request.get_json(force=True)
    uid  = data.get("id","").strip().lower()
    pin  = data.get("pin","").strip()
    now  = time.time()
    fl   = failed_logins.get(uid,{"count":0,"locked_until":0.0})
    if fl["locked_until"] > now:
        return jsonify({"error":f"Locked. Try in {int((fl['locked_until']-now)/60)+1} min."}),429
    user = USERS.get(uid)
    if not user or user["pin"] != pin:
        fl["count"] += 1
        if fl["count"] >= 5: fl["locked_until"] = now+900
        failed_logins[uid] = fl
        left = max(0,5-fl["count"])
        if fl["count"] >= 5:
            return jsonify({"error":"Account locked for 15 minutes."}),429
        return jsonify({"error":f"Invalid ID or PIN. {left} attempt(s) left."}),401
    failed_logins.pop(uid,None)
    session.permanent = True
    session["uid"]   = uid
    session["role"]  = user["role"]
    session["name"]  = user["name"]
    session["phone"] = user["phone"]
    return jsonify({"ok":True,"role":user["role"]})

@app.route("/logout")
def logout():
    session.clear(); return redirect(url_for("login_page"))

@app.route("/dashboard")
@login_required
def dashboard():
    return render_template("dashboard.html",
        uid=session["uid"], role=session["role"], name=session["name"])

@app.route("/api/state")
@login_required
def api_state():
    with state_lock:
        ent = system_state["entries"]
        ex  = system_state["exits"]
        em  = system_state["emergency"]
        cam = system_state["camera_active"]
    occ = max(0, ent - ex)
    return jsonify({"entries":ent,"exits":ex,"occupancy":occ,"capacity":CAPACITY,
                    "occupancy_pct":min(round(occ/CAPACITY*100,1),100),
                    "emergency":em,"camera_active":cam,
                    "timestamp":datetime.now().strftime("%H:%M:%S")})

@app.route("/api/emergency", methods=["POST"])
@login_required
def api_emergency():
    action = request.get_json(force=True).get("action","")
    with state_lock:
        if action == "activate":   system_state["emergency"] = True
        elif action == "deactivate": system_state["emergency"] = False
    return jsonify({"ok":True,"emergency":system_state["emergency"]})

@app.route("/api/staff", methods=["GET"])
@login_required
@admin_required
def api_staff_list():
    all_staff = staff_db.copy()

    for uid, user in USERS.items():
        if user["role"] == "staff":
            all_staff.append({
                "name": user.get("name") or "Staff",
                "id": uid,
                "phone": user.get("phone") or "—"
            })

    return jsonify(all_staff)

@app.route("/api/staff", methods=["POST"])
@login_required
@admin_required
def api_staff_add():
    d = request.get_json(force=True)
    n,i,p = d.get("name","").strip(),d.get("id","").strip(),d.get("phone","").strip()
    if not n or not i or not p:
        return jsonify({"error":"All fields are required."}),400
    if any(s["id"]==i for s in staff_db):
        return jsonify({"error":"Employee ID already exists."}),409
    staff_db.append({"name":n,"id":i,"phone":p})
    return jsonify({"ok":True})

@app.route("/api/staff/<empid>", methods=["DELETE"])
@login_required
@admin_required
def api_staff_delete(empid):
    before = len(staff_db)
    staff_db[:] = [s for s in staff_db if s["id"] != empid]
    if len(staff_db) == before:
        return jsonify({"error":"Not found."}),404
    return jsonify({"ok":True})

@app.route("/api/profile", methods=["GET"])
@login_required
def api_profile_get():
    uid = session["uid"]
    return jsonify({"name":USERS[uid]["name"],"phone":USERS[uid]["phone"]})

@app.route("/api/profile", methods=["POST"])
@login_required
def api_profile_update():
    d = request.get_json(force=True)
    uid = session["uid"]
    name  = d.get("name","").strip()
    phone = d.get("phone","").strip()
    if name:  USERS[uid]["name"]=name;  session["name"]=name
    if phone: USERS[uid]["phone"]=phone; session["phone"]=phone
    return jsonify({"ok":True,"name":USERS[uid]["name"],"phone":USERS[uid]["phone"]})

@app.route("/api/cameras")
@login_required
def api_cameras():
    with state_lock: cam1 = system_state["camera_active"]
    return jsonify([
        {"id":1,"name":"Camera 01 — Main Entrance", "exit":"Exit 1","active":cam1},
        {"id":2,"name":"Camera 02 — Side Exit A",   "exit":"Exit 2","active":True},
        {"id":3,"name":"Camera 03 — Rear Exit",     "exit":"Exit 3","active":False},
        {"id":4,"name":"Camera 04 — Emergency Exit","exit":"Exit 4","active":True},
    ])

@app.route("/api/exits")
@login_required
def api_exits():
    with state_lock:
        t_in=system_state["entries"]; t_out=system_state["exits"]
        cam1=system_state["camera_active"]
    return jsonify([
        {"name":"Exit 1 — Main Entrance", "entries":t_in,            "exits":t_out,           "cam":"Camera 01","cam_active":cam1},
        {"name":"Exit 2 — Side Exit A",   "entries":round(t_in*.28), "exits":round(t_out*.30),"cam":"Camera 02","cam_active":True},
        {"name":"Exit 3 — Rear Exit",     "entries":round(t_in*.10), "exits":round(t_out*.10),"cam":"Camera 03","cam_active":False},
        {"name":"Exit 4 — Emergency Exit","entries":round(t_in*.07), "exits":round(t_out*.05),"cam":"Camera 04","cam_active":True},
    ])

# ── AI Emergency Chat ─────────────────────────────────────
# NEW FEATURE: AI-powered emergency assistant (Gemini API)
# Only active when emergency mode is on.
# Frontend calls POST /api/ai_help with {"message": "..."}.
# Backend forwards to Gemini and returns the guidance text.

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")   # Set this in your environment

EMERGENCY_SYSTEM_PROMPT = """You are RAQABA Emergency AI Assistant.
You are embedded in a real-time building occupancy and evacuation monitoring system.
When a user reports an emergency situation, respond with clear, calm, actionable guidance.
Keep responses short (2–4 sentences maximum). Use bullet points if listing multiple actions.
Focus on: evacuation routes, crowd management, first aid coordination, and contacting emergency services.
Always end with "Contact emergency services (911/998) if not already done." when life is at risk.
Respond in the same language the user writes in (Arabic or English)."""

@app.route("/api/ai_help", methods=["POST"])
@login_required
def api_ai_help():
    """
    Emergency AI assistant endpoint.
    Accepts: {"message": "<user's emergency description>"}
    Returns: {"reply": "<AI guidance text>"}
    Requires emergency mode to be active (checked on frontend and here).
    """
    # Safety guard: only respond during active emergency
    with state_lock:
        is_emergency = system_state["emergency"]
    if not is_emergency:
        return jsonify({"error": "Emergency mode is not active."}), 403

    data    = request.get_json(force=True)
    message = data.get("message", "").strip()
    if not message:
        return jsonify({"error": "Empty message."}), 400

    # ── Try Gemini API ────────────────────────────────────
    if GEMINI_API_KEY:
        try:
            import urllib.request, json as _json
            url     = ("https://generativelanguage.googleapis.com/v1beta/models/"
                       "gemini-2.0-flash:generateContent?key=" + GEMINI_API_KEY)
            payload = _json.dumps({
                "system_instruction": {"parts": [{"text": EMERGENCY_SYSTEM_PROMPT}]},
                "contents": [{"parts": [{"text": message}]}]
            }).encode()
            req = urllib.request.Request(
                url, data=payload,
                headers={"Content-Type": "application/json"}, method="POST"
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                result  = _json.loads(resp.read())
                reply   = result["candidates"][0]["content"]["parts"][0]["text"]
            return jsonify({"reply": reply})
        except Exception as e:
            print(f"[RAQABA] Gemini API error: {e}")
            # Fall through to mock responses below

    # ── Fallback mock responses (no API key / API error) ──
    # Keyword-based quick guidance for demo / offline use
    msg_lower = message.lower()
    if any(w in msg_lower for w in ["smoke", "fire", "دخان", "حريق"]):
        reply = ("Evacuate the area immediately via the nearest exit away from the smoke. "
                 "Do NOT use elevators. Activate the fire alarm if not already triggered. "
                 "Contact emergency services (911/998) if not already done.")
    elif any(w in msg_lower for w in ["faint", "collapse", "unconscious", "إغماء", "سقط"]):
        reply = ("Keep the person lying flat and ensure airway is clear. "
                 "Do not move them unless in immediate danger. "
                 "Send someone to meet emergency services at the entrance. "
                 "Contact emergency services (911/998) if not already done.")
    elif any(w in msg_lower for w in ["panic", "crowd", "crush", "تدافع", "ازدحام"]):
        reply = ("Open all available exits immediately to reduce crowd density. "
                 "Direct people calmly using PA system — avoid running. "
                 "Deploy staff to Exit 2 and Exit 3 to guide flow. "
                 "Contact emergency services (911/998) if not already done.")
    elif any(w in msg_lower for w in ["stuck", "trapped", "cannot exit", "عالق", "لا يمكن الخروج"]):
        reply = ("Locate affected persons via camera feed and dispatch staff immediately. "
                 "Direct them to the nearest unobstructed exit. "
                 "Use PA system to provide verbal guidance. "
                 "Contact emergency services (911/998) if not already done.")
    elif any(w in msg_lower for w in ["bomb", "threat", "قنبلة", "تهديد"]):
        reply = ("Initiate full building evacuation immediately. "
                 "Do not touch any suspicious objects. "
                 "Contact security and emergency services (911/998) immediately.")
    else:
        reply = ("Stay calm and assess the situation. "
                 "Ensure all exits are clear and guide people toward the nearest safe exit. "
                 "Assign available staff to assist vulnerable individuals. "
                 "Contact emergency services (911/998) if not already done.")

    return jsonify({"reply": reply})


@app.route("/api/admin_contact")
@login_required
def api_admin_contact():
    u = USERS.get("admin",{})
    return jsonify({"name":u.get("name","Admin"),"phone":u.get("phone","—")})

@app.route("/video_feed")
@login_required
def video_feed():
    return Response(stream_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")

if __name__ == "__main__":
       threading.Thread(target=video_loop, daemon=True).start()
print("\n" + "="*48)
print("  RAQABA  →  http://localhost:5000")
print("  admin/1234   |   staff/1234")
print("="*48 + "\n")
app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    
    