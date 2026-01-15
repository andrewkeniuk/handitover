# HandItOver

A small utility that detects an open/closed hand gesture and:
- on closed hand: captures a screenshot region and runs OCR to copy recognized text to the clipboard
- on open hand: pastes the clipboard into the focused application

This utility uses MediaPipe (Tasks API) for hand detection and Tesseract for OCR to capture and process hand gestures.

## Quick overview
- Detection: MediaPipe Hand Landmarker (Tasks API, mediapipe >= 0.10.x)
- OCR: Tesseract via `pytesseract` (system dependency)
- Clipboard: `pyperclip` and automated paste with `pyautogui`

## Requirements
- Windows (tested)
- Python 3.10+ recommended for mediapipe 0.10.x wheels
- Tesseract OCR installed (see below)
- Project Python deps in `requirements.txt`

## Install (recommended: inside a virtualenv)
1. Create and activate a venv (PowerShell):

   ```powershell
   python -m venv .venv
   & .venv\Scripts\Activate.ps1
   ```

2. Install Python packages:

   ```powershell
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```



3. Install Tesseract OCR (Windows):
   - Download the UB Mannheim build: https://github.com/UB-Mannheim/tesseract/wiki
   - Install and add the Tesseract install folder (e.g., `C:\Program Files\Tesseract-OCR`) to your PATH;
     or set the path explicitly in the code (example in `handitover.py`):

   ```python
   import pytesseract
   pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
   ```

## Hand Landmarker model (Tasks API)
- The Tasks API requires a `hand_landmarker.task` model file. The script will look for this file in the project directory, and `handitover.py` will attempt to download it automatically if missing. The canonical model URL (hint):

  https://storage.googleapis.com/mediapipe-assets/hand_landmarker.task

- If automatic download fails, download the model manually and place it next to the script.

## Run
- From project root (with venv active):

  ```powershell
  python handitover.py
  ```

- Press `` ` `` (backtick) in the console to quit gracefully.

## Tips to improve OCR quality
- Preprocess the captured image before sending to Tesseract:
  - Convert to grayscale, upscale (2x), apply denoising or bilateral filter, then adaptive threshold.
  - Example: `pytesseract.image_to_string(processed_image, config='--oem 3 --psm 6')`.
- Use `pytesseract.image_to_data()` to inspect per-line confidence and discard low-confidence results.
- Consider alternative OCR engines if needed: `easyocr` or `paddleocr` for handwriting/complex layouts.

## Packaging to a single executable (optional)
- Use PyInstaller; include the model and any data files:

  ```powershell
  pip install pyinstaller
  pyinstaller --onefile --add-data "hand_landmarker.task;." --noconsole handitover.py
  ```

- Notes when packaging:
  - Tesseract is a system dependency; do not attempt to bundle `tesseract.exe`. Provide instructions to users to install Tesseract and set PATH.
  - When PyInstaller bundles files, locate the model using `sys._MEIPASS` when `getattr(sys,'frozen',False)` is True.
  - When PyInstaller bundles files, locate the model using `sys._MEIPASS` when `getattr(sys,'frozen',False)` is True.

## Configurable options
- `THRESHOLD` and `HOLD_TIME` (in `handitover.py`) control gesture sensitivity and how long a gesture must hold before triggering capture/paste. Tune these values for your camera distance and lighting.
- `screenshot` bounding box (in `handitover.py`) can be changed to restrict the OCR area.

## Safety & UX
- Pasting to the active window injects text — consider showing a short countdown or requiring a confirmation hotkey before pasting.
- Add a debug/log mode that saves captured images and OCR outputs to `./debug_samples/` to tune OCR preprocessing.

## Troubleshooting
- `ImportError` for `mediapipe`: ensure you're in the correct venv and installed `mediapipe` for your Python version. mediapipe 0.10.x is distributed for modern Python versions; older `mp.solutions` examples require different package versions.
- `TesseractNotFoundError`: set `pytesseract.pytesseract.tesseract_cmd` to the Tesseract executable path or add it to PATH.
- Camera not opening: confirm no other app uses the camera and that `cv2.VideoCapture(0)` returns open.

## Next improvements (suggestions)
- Run OCR in a background thread to avoid UI blocking.
- Auto-calibrate the gesture threshold on startup.
- Add a small GUI for settings (threshold, language, bounding box).

## License
Use as you like; add a license file if you plan to publish.
