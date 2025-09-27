# NhanDienCuChi_custom_vi_fixed.py
import time, webbrowser, os, sys, subprocess, tempfile, pathlib
from collections import deque
import cv2 as cv
import mediapipe as mp
import numpy as np

# giảm log rác
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
os.environ.setdefault("OPENCV_VIDEOIO_PRIORITY_MSMF", "0")  # ưu tiên DirectShow

# ===== CẤU HÌNH =====
COOLDOWN_SEC = 2.0
CONSISTENT_FRAMES = 5
SHOW_FPS = True

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Không xét ngón cái cho đơn giản/ổn định
FINGER_TIPS = [8, 12, 16, 20]    # trỏ, giữa, áp út, út
FINGER_PIPS = [6, 10, 14, 18]

# ---------- TIỆN ÍCH HÀNH ĐỘNG ----------
def open_url(url: str):
    try:
        if webbrowser.open(url):
            return
    except Exception:
        pass
    if sys.platform.startswith("win"):
        try:
            os.startfile(url)  # type: ignore[attr-defined]
            return
        except Exception:
            subprocess.Popen(["cmd", "/c", "start", url], shell=True)
    elif sys.platform == "darwin":
        subprocess.Popen(["open", url])
    else:
        subprocess.Popen(["xdg-open", url])

def speak_vi(text: str):
    """Nói tiếng Việt. Ưu tiên pyttsx3; nếu không, dùng SAPI/say/espeak nếu có."""
    # 1) pyttsx3 (nếu đã cài)
    try:
        import pyttsx3
        eg = pyttsx3.init()
        for v in eg.getProperty("voices"):
            if ("vi" in "".join(getattr(v, "languages", [])).lower()) or ("vietnam" in v.name.lower()):
                eg.setProperty("voice", v.id); break
        eg.say(text); eg.runAndWait(); return
    except Exception:
        pass
    # 2) PowerShell SAPI (Windows)
    if sys.platform.startswith("win"):
        t = text.replace('"', '`"')
        ps = (
            'Add-Type -AssemblyName System.Speech; '
            '$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; '
            '$v=$s.GetInstalledVoices()|?{$_.VoiceInfo.Culture.Name -eq "vi-VN"}|Select -First 1; '
            'if($v){$s.SelectVoice($v.VoiceInfo.Name)}; '
            f'$s.Speak("{t}");'
        )
        try:
            subprocess.Popen(["powershell","-NoProfile","-Command", ps]); return
        except Exception:
            pass
    # 3) macOS say
    if sys.platform == "darwin":
        try:
            subprocess.Popen(["say", text]); return
        except Exception:
            pass
    # 4) Linux espeak (nếu có)
    try:
        subprocess.Popen(["espeak", text]); return
    except Exception:
        pass
    # 5) In ra console
    print("[SAY]", text)

def show_text_in_browser(text: str):
    """Tạo file HTML tạm (UTF-8) hiển thị chữ thật to rồi mở bằng trình duyệt."""
    html = f"""<!doctype html>
<html lang="vi"><meta charset="utf-8">
<title>Kết quả</title>
<style>body{{display:grid;place-items:center;height:100vh;margin:0;background:#111;color:#0f0;font-family:Segoe UI, Arial}}h1{{font-size:12vh;letter-spacing:.1em}}</style>
<h1>{text}</h1>
</html>"""
    tmp = pathlib.Path(tempfile.gettempdir()) / "say_khoa_de.html"
    tmp.write_text(html, encoding="utf-8")
    open_url(str(tmp))

# ---------- PHÂN LOẠI CỬ CHỈ ----------
def classify_gesture(landmarks, H, W):
    """
    Trả về (label, extended_bits, n_ext)
      - FIST: 4 ngón đều gập + tip gần cổ tay (nghiêm ngặt)
      - ONE : đúng 1 ngón duỗi (ưu tiên ngón trỏ)
      - TWO : đúng 2 ngón duỗi và là trỏ + giữa (✌️)
      - THREE: đúng 3 ngón duỗi và là trỏ + giữa + áp út
      - PALM: >=4 ngón duỗi
      - UNKNOWN: khác
    """
    if landmarks is None: 
        return "UNKNOWN", [False]*4, 0

    pts = np.array([(int(l.x*W), int(l.y*H)) for l in landmarks], np.int32)
    wrist = pts[0]
    palm_len = np.linalg.norm(pts[9] - wrist) + 1e-6
    margin = 0.12 * palm_len

    extended = [(pts[t,1] < pts[p,1] - margin) for t, p in zip(FINGER_TIPS, FINGER_PIPS)]
    n_ext = int(np.sum(extended))

    curled_all = all(pts[t,1] > pts[p,1] + margin for t, p in zip(FINGER_TIPS, FINGER_PIPS))
    tip_dists = [np.linalg.norm(pts[t] - wrist) for t in FINGER_TIPS]
    closeness = (np.mean(tip_dists) / palm_len)

    # FIST
    if n_ext == 0 and curled_all and closeness < 0.95:
        return "FIST", extended, n_ext
    # ONE (ưu tiên ngón trỏ, nhưng chấp nhận bất kỳ 1 ngón)
    if n_ext == 1:
        return "ONE", extended, n_ext
    # TWO (chỉ trỏ + giữa)
    if n_ext == 2 and extended[0] and extended[1]:
        return "TWO", extended, n_ext
    # THREE (trỏ + giữa + áp út)
    if n_ext == 3 and extended[0] and extended[1] and extended[2]:
        return "THREE", extended, n_ext
    # PALM (>=4)
    if n_ext >= 4:
        return "PALM", extended, n_ext
    return "UNKNOWN", extended, n_ext

def do_action(label: str):
    ACTIONS = {
        "FIST":  lambda: open_url("https://www.google.com"),
        "ONE":   lambda: open_url("https://www.youtube.com"),
        "TWO":   lambda: (speak_vi("Khoa dê"), show_text_in_browser("KHOA DÊ")),
        "THREE": lambda: open_url("https://www.facebook.com"),
        # "PALM":  lambda: None,  # có thể map thêm nếu muốn
    }
    fn = ACTIONS.get(label)
    if fn: fn()

# ---------- MAIN ----------
def main():
    cap = cv.VideoCapture(0, cv.CAP_DSHOW)
    if not cap.isOpened(): cap = cv.VideoCapture(0)
    if not cap.isOpened(): raise SystemExit("Không mở được webcam.")

    last_action = 0.0
    recent = deque(maxlen=CONSISTENT_FRAMES)
    t_prev = time.time()

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as hands:

        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv.flip(frame, 1)
            H, W = frame.shape[:2]

            res = hands.process(cv.cvtColor(frame, cv.COLOR_BGR2RGB))
            has_hand = bool(res.multi_hand_landmarks)

            label, bits, n_ext = "UNKNOWN", [False]*4, 0
            hand_side = ""
            if has_hand:
                lm = res.multi_hand_landmarks[0]
                label, bits, n_ext = classify_gesture(lm.landmark, H, W)

                # vẽ landmarks
                mp_drawing.draw_landmarks(
                    frame, lm, mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(255,255,255), thickness=2)
                )
                recent.append(label)

                # tay trái/phải (nếu có)
                if res.multi_handedness:
                    hand_side = res.multi_handedness[0].classification[0].label  # 'Left' / 'Right'

            decided = recent[-1] if recent else "UNKNOWN"
            stable = (len(recent) == recent.maxlen) and (len(set(recent)) == 1)

            cv.putText(frame, f"Hand: {'YES' if has_hand else 'NO'} {hand_side}", (10, 24),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255) if has_hand else (0,0,255), 2)
            cv.putText(frame, f"Gesture: {decided}{' (stable)' if stable else ''}", (10, 54),
                       cv.FONT_HERSHEY_SIMPLEX, 0.7,
                       (0,255,0) if decided!='UNKNOWN' else (0,0,255), 2)
            cv.putText(frame, f"Extended: {bits} -> {n_ext}", (10, 82),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (200,255,200), 2)

            if SHOW_FPS:
                t_now = time.time(); fps = 1.0 / max(1e-6, (t_now - t_prev)); t_prev = t_now
                cv.putText(frame, f"FPS: {fps:.1f}", (W-120, 24),
                           cv.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

            # kích hoạt khi: có tay + stable + cooldown
            if has_hand and stable and (time.time() - last_action > COOLDOWN_SEC):
                if decided in ("FIST", "ONE", "TWO", "THREE"):
                    do_action(decided)
                    last_action = time.time()
                    msg = {
                        "FIST":  "OPEN GOOGLE",
                        "ONE":   "OPEN YOUTUBE",
                        "TWO":   "SAY + SHOW 'KHOA DÊ'",
                        "THREE": "OPEN FACEBOOK",
                    }[decided]
                    cv.putText(frame, f"Action: {msg}", (10, 110),
                               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

            cv.putText(frame, "FIST=Google | ONE=YouTube | TWO=Speak+Show 'KHOA DÊ' | THREE=Facebook | Q=Quit",
                       (10, H-10), cv.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

            cv.imshow("Nhan Dien Cu Chi (custom vi)", frame)
            key = cv.waitKey(1) & 0xFF
            if key in (27, ord('q'), ord('Q')): break

    cap.release(); cv.destroyAllWindows()

if __name__ == "__main__":
    main()
