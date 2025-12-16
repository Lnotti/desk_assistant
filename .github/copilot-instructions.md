# Copilot instructions for desk_assistant_project ✅

## Project summary
- Small Raspberry Pi vision prototype: uses a local YOLOv8 model (`yolov8n.pt`) to run object detection from the Pi camera. Key scripts: `vision_test.py` (real-time detection via GStreamer/libcamera + OpenCV + ultralytics YOLO) and `camera_test.py` (simple Picamera2 access test).

## Quick start (developer workflow) 🔧
- Run the camera access check:
  - python3 camera_test.py
- Run the live detection demo:
  - python3 vision_test.py

Notes: ensure camera is enabled (raspi-config) and the system has libcamera/GStreamer installed if using `vision_test.py`.

## Key files & roles
- `vision_test.py` — main detection loop and the best example of how to use the YOLO model in streaming mode and how to consume detection results.
- `camera_test.py` — minimal Picamera2 check for camera access and permissions.
- `yolov8n.pt` — bundled YOLOv8-nano model file used by default (fast / lightweight).

## Runtime & dependencies (what to install/test) ⚙️
- Python packages: `ultralytics`, `opencv-python`/`opencv-python-headless` (on Pi you may need the OS packages), optionally `picamera2` if you want Picamera2 access.
- OS packages: `libcamera`, `gstreamer` (and usual GStreamer plugins) are required for the GStreamer pipeline used in `vision_test.py`.

Example (not exhaustive):
- apt: install libcamera & gstreamer plugins (OS-specific)
- pip3: `pip3 install ultralytics opencv-python` (or `opencv-python-headless` when appropriate)

## Project-specific patterns & gotchas (useful for an AI agent) 💡
- Use the GStreamer pipeline string in `vision_test.py` to open the camera via OpenCV:
  - `cv2.VideoCapture(GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER)`
  - If `cap.isOpened()` is false, the pipeline or system GStreamer/libcamera is misconfigured.
- Load the model by filename: `model = YOLO(MODEL_NAME)` where `MODEL_NAME = 'yolov8n.pt'` in repo root.
- Real-time detection optimization: call the model as `model(frame, verbose=False, stream=True)` — **stream=True** yields an iterator of `results` and is required by this project for efficient loops.
- Result parsing pattern used in `vision_test.py`:
  - For each `result` in `results`: check `result.boxes`; get labels from `result.names`; and for each `box`, access `box.cls` and `box.conf` tensors (they call `.cpu().numpy()` then index), e.g.:
    ```py
    cls_id = int(box.cls.cpu().numpy()[0])
    conf = box.conf.cpu().numpy()[0]
    label = result.names[cls_id]
    if conf > 0.5: print(f"Detected: {label} (Confidence: {conf:.2f})")
    ```
- Maintain the default image size / pipeline configuration (640×480, 30 fps) unless you intentionally change capture performance and downstream handling.

## Debugging tips / common failure modes ⚠️
- If `cap.isOpened()` fails: check GStreamer, libcamera, and that the pipeline string matches your hardware.
  - Note: pip-installed OpenCV inside a virtual environment is often built without GStreamer support (so `cv2.CAP_GSTREAMER` will fail even when system GStreamer is present). Check `cv2.getBuildInformation()` for `GStreamer: NO` in your venv. `vision_test.py` now falls back to `Picamera2` when GStreamer capture is unavailable. To force GStreamer, install the system OpenCV package (e.g., `sudo apt install python3-opencv`) or recreate the venv with `--system-site-packages`.
- If YOLO fails to load: confirm `yolov8n.pt` exists in the working directory or change `MODEL_NAME` to a valid path.
- For Picamera2-related errors: run `python3 camera_test.py` to reproduce and capture error stack trace; sensor initialization requires a short warmup (`time.sleep(2)` in the test).
- Use `KeyboardInterrupt` (Ctrl+C) to stop `vision_test.py` — the script handles it and cleans up `cap.release()`.

## Recommended edits & places AI agents frequently change 🔧
- When adding new detection handling or output (save detections, draw boxes, write JSON logs, or publish messages), follow the existing `results` iteration pattern and the tensor->numpy conversion approach.
- If adding dataset/model switching, centralize model path in `MODEL_NAME` and avoid hardcoding paths elsewhere.
- Keep `stream=True` for continuous frame processing; if switching to batch/frame-by-frame detection, change the call site explicitly and update the loop.

## Tests and automation 🧪
- A small unit test suite exists under `tests/` (uses `pytest`).
- Run tests with: `python3 -m pytest -q` (inside your venv).
- There is a testable helper `process_frame(model, frame, conf_thresh=0.5)` exported from `vision_test.py` — use it when writing unit tests (the tests mock model results rather than requiring a live camera).

## Example tasks and verbs an AI agent can safely perform ✅
- Add a command-line flag to select model path or confidence threshold.
- Add an option to write annotated frames to disk when detections exceed a threshold (see `vision_test.py --save-dir` and `--save-on-detect`).
- Display an overlay window with `vision_test.py --display` (press `q` to quit the window).
- Expand or add tests that mock different `result` shapes (multiple boxes, multiple results, edge cases).

---
If anything looks incomplete or you'd like more examples (e.g., a utility to draw/save boxes, or a short `requirements.txt`), tell me where you'd prefer them and I will iterate. 🙋‍♂️
