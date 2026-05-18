# RAQABA | رقابة
Smart Occupancy & Evacuation Monitoring System

---

## Quick Start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Run
python app.py

# 3. Open browser
http://localhost:5000
```

---

## Demo Accounts

| Role  | Employee ID | PIN  |
|-------|-------------|------|
| Admin | admin       | 1234 |
| Staff | staff       | 1234 |

First login → set your name and phone in **My Profile**.

---

## How it works

- `videos/demo.mp4` plays in a loop (top-down door camera simulation)
- On first run, **YOLOv8n** (~6 MB) downloads automatically and runs on every frame
- People crossing the yellow **COUNT LINE** are counted: downward = entry, upward = exit
- Occupancy = entries − exits, updated live on the dashboard

### Use your own video or webcam

Edit `VIDEO_PATH` in `app.py`:

```python
VIDEO_PATH = "videos/your_video.mp4"   # any video file
VIDEO_PATH = 0                          # webcam index
```

Adjust `COUNT_LINE_Y` to match where your door threshold appears in frame.

---

## Project structure

```
raqaba/
├── app.py              ← Flask server + detection engine
├── requirements.txt
├── README.md
├── videos/
│   └── demo.mp4        ← Simulated top-down entrance footage
└── templates/
    ├── login.html
    └── dashboard.html
```
