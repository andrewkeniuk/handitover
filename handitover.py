import time
import os
import sys
import cv2
import numpy as np
import math
import pyautogui
import re
import threading
import msvcrt

import pytesseract
from pytesseract import Output
# adjust path if Tesseract is installed elsewhere
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

import pyperclip
from PIL import ImageGrab

# MediaPipe Tasks imports
from mediapipe.tasks.python.vision import hand_landmarker as hl_module
from mediapipe.tasks.python.vision.core import image as mp_image
from mediapipe.tasks.python.core import base_options as base_options_lib
from mediapipe.tasks.python.vision import RunningMode


MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL_HINT = "https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task"

# Event used to signal shutdown (set when backtick ` is pressed in console)
stop_event = threading.Event()


def _keyboard_monitor(stop_evt: threading.Event):
    """Background thread that listens for the backtick (`) key in the console
    and sets `stop_event` to request shutdown. Uses msvcrt so no extra
    dependencies are required (Windows-only, which matches your environment).
    """
    try:
        while not stop_evt.is_set():
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch == '`':
                    print("` pressed — shutting down gracefully.")
                    stop_evt.set()
                    return
            time.sleep(0.05)
    except Exception:
        # If keyboard monitoring fails, do not crash the main app; just stop monitoring
        return

def screenshot():
    """Capture and preprocess screen region for OCR."""
    screen_width, screen_height = pyautogui.size()
    left = int(screen_width * 0.05)
    top = int(screen_height * 0.10)
    right = int(screen_width * 0.90)
    bottom = int(screen_height * 0.95)
    
    img = ImageGrab.grab(bbox=(left, top, right, bottom))
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    return th


def ocr_with_confidence(image, avg_conf_threshold=60, tesseract_config='--oem 3 --psm 6', char_whitelist: str = None):
    """
    Run Tesseract and reconstruct text preserving line breaks/spacing using layout info.
    Returns (text_with_lines, avg_confidence, accept_boolean).
    """
    config = tesseract_config
    if char_whitelist:
        config = config + f" -c tessedit_char_whitelist={char_whitelist}"
    data = pytesseract.image_to_data(image, output_type=Output.DICT, config=config)

    # Extract text data
    n = len(data.get('text', []))
    groups = {}
    per_word_confs = []
    
    for i in range(n):
        txt = (data['text'][i] or '').strip()
        if not txt:
            continue
            
        try:
            conf = float(data['conf'][i])
        except (ValueError, TypeError):
            conf = -1.0
            
        # Group by line structure
        block = data.get('block_num', [0]*n)[i]
        par = data.get('par_num', [0]*n)[i]
        line = data.get('line_num', [0]*n)[i]
        left = data.get('left', [0]*n)[i]
        
        key = (block, par, line)
        groups.setdefault(key, []).append((left, txt, conf))
        if conf >= 0:
            per_word_confs.append(conf)

    # Reconstruct text preserving layout
    lines = []
    for key in sorted(groups.keys()):
        words = sorted(groups[key], key=lambda x: x[0])
        line_words = [w for _, w, _ in words]
        if line_words:
            lines.append(' '.join(line_words))

    final_text = '\n'.join(lines)
    avg_conf = float(np.mean(per_word_confs)) if per_word_confs else 0.0
    accept = avg_conf >= avg_conf_threshold and len(final_text.strip()) > 0
    return final_text, avg_conf, accept


def postprocess_symbols(text: str) -> str:
    """Convert text operators and Greek letters to Unicode symbols."""
    if not text:
        return text
    
    mappings = {
        '->': '→', '=>': '⇒', '<=': '≤', '>=': '≥', '!=': '≠', '==': '=',
        'sqrt': '√', 'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'infty': '∞',
    }
    
    # Replace longer patterns first to avoid partial matches
    for pattern in sorted(mappings.keys(), key=len, reverse=True):
        text = re.sub(re.escape(pattern), mappings[pattern], text, flags=re.IGNORECASE)
    return text


def ensure_model(path: str) -> str:
    if os.path.exists(path):
        return path
    print(f"Model not found at {path}.")
    print("Download a MediaPipe Hand Landmarker task model and save it to this path.")
    print(f"Suggested URL: {MODEL_URL_HINT}")
    sys.exit(1)


def main():
    # Constants
    FINGERTIP_INDICES = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky
    THRESHOLD = 35  # pixel distance threshold
    HOLD_TIME = 0.3  # seconds
    OCR_CONF_THRESHOLD = 60
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    
    model_path = os.path.join(os.path.dirname(__file__), MODEL_FILENAME)
    model_path = ensure_model(model_path)

    base_options = base_options_lib.BaseOptions(model_asset_path=model_path)
    options = hl_module.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        running_mode=RunningMode.VIDEO,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open camera")
        return
    
    #state variables
    state = 0
    _condition = None
    _condition_start = 0.0

    with hl_module.HandLandmarker.create_from_options(options) as landmarker:
        # start keyboard monitor thread (press ` to exit)
        kb_thread = threading.Thread(target=_keyboard_monitor, args=(stop_event,), daemon=True)
        kb_thread.start()

        last_frame_time = 0
        while not stop_event.is_set():
            success, frame = cap.read()
            if not success:
                break
                
            now = time.time()
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp_image.Image(mp_image.ImageFormat.SRGB, rgb_frame)

            # Calculate FPS
            fps = 1.0 / (now - last_frame_time) if last_frame_time else 0.0
            last_frame_time = now

            # Hand detection
            timestamp_ms = int(now * 1000)
            result = landmarker.detect_for_video(mp_img, timestamp_ms)

            # Process hand landmarks
            if result and result.hand_landmarks:
                h, w, _ = frame.shape
                for hand_landmarks in result.hand_landmarks:
                    # Draw all landmarks
                    for lm in hand_landmarks:
                        x, y = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (x, y), 5, (255, 0, 255), -1)
                    
                    # Collect fingertip points
                    pts = []
                    for idx in FINGERTIP_INDICES:
                        lm = hand_landmarks[idx]
                        pts.append((int(lm.x * w), int(lm.y * h)))
                    
                    # Draw lines between fingertips and distances
                    for i in range(len(pts) - 1):
                        p1, p2 = pts[i], pts[i + 1]
                        cv2.line(frame, p1, p2, (0, 255, 0), 2)
                        distance = int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                        mid_x, mid_y = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                        cv2.putText(frame, f'{distance}px', (mid_x + 5, mid_y + 5), FONT, 0.5, (0, 255, 0), 1)
                    
                    # Calculate average fingertip distance
                    if len(pts) >= 5:
                        distances = [
                            math.hypot(pts[i][0] - pts[i+1][0], pts[i][1] - pts[i+1][1])
                            for i in range(4)
                        ]
                        avg_dist = sum(distances) / 4
                        
                        # State machine based on hand gesture
                        if avg_dist < THRESHOLD:
                            if _condition != 'closed':
                                _condition = 'closed'
                                _condition_start = now
                            elif now - _condition_start >= HOLD_TIME and state == 0:
                                img_for_ocr = screenshot()
                                text_filtered, _, accept = ocr_with_confidence(img_for_ocr, avg_conf_threshold=OCR_CONF_THRESHOLD)
                                if accept:
                                    text_final = postprocess_symbols(text_filtered)
                                    pyperclip.copy(text_final)
                                    state = 1
                        else:
                            if _condition != 'open':
                                _condition = 'open'
                                _condition_start = now
                            elif now - _condition_start >= HOLD_TIME and state == 1:
                                pyautogui.hotkey('ctrl', 'v')
                                state = 0
            
            # Display status
            cv2.putText(frame, f"State: {state}", (15, 30), FONT, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"FPS: {int(fps)}", (15, 60), FONT, 1, (0, 255, 0), 1)
            
            # Uncomment to display window (for debugging)
            # cv2.imshow("HandItOver", frame)
            # if cv2.waitKey(1) & 0xFF == 27:
            #     break

    # signal shutdown to background monitor (no-op if already set) and clean up
    stop_event.set()
    cap.release()
    cv2.destroyAllWindows()
    try:
        kb_thread.join(timeout=0.5)
    except Exception:
        pass


if __name__ == "__main__":
    main()
