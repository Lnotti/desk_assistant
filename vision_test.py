import cv2
from ultralytics import YOLO
import time
import threading
import http.server
import socketserver
import socket

# Latest JPEG frame for HTTP MJPEG streaming (set from main loop when overlays are drawn)
latest_frame_jpeg = None


def process_frame(model, frame, conf_thresh=0.5, return_results=False):
    """Run the YOLO model on a single frame and return detections.

    By default this returns a list of (label, conf) tuples so it's simple to
    assert in unit tests. If `return_results` is True, also return the raw
    list of `results` so callers can draw overlays using bounding box data.
    """
    detections = []
    results_iter = model(frame, verbose=False, stream=True)

    # Exhaust the iterator into a list so it can be reused for overlays
    results_list = [r for r in results_iter]

    for result in results_list:
        if result.boxes:
            names = result.names
            for box in result.boxes:
                cls_id = int(box.cls.cpu().numpy()[0])
                conf = box.conf.cpu().numpy()[0]
                label = names[cls_id]
                if conf > conf_thresh:
                    detections.append((label, float(conf)))

    if return_results:
        return detections, results_list
    return detections

# --- Configuration ---
# Setting CAMERA_ID is irrelevant now, but kept for clarity
CAMERA_ID = 0 
MODEL_NAME = 'yolov8n.pt' # YOLOv8 nano model (fastest and lightest)

def main():
    """Main entrypoint for running live detection (kept out of module import path)."""
    # 1. Load the pre-trained YOLO model
    model = YOLO(MODEL_NAME)

    # 2. Open the video capture device using the GStreamer pipeline
    # This explicitly forces OpenCV to use the modern libcamera stack,
    # which is necessary on Raspberry Pi OS Bookworm or later.
    GSTREAMER_PIPELINE = (
        'libcamerasrc ! '
        'video/x-raw, width=640, height=480, framerate=30/1 ! '
        'videoconvert ! '
        'video/x-raw, format=BGR ! appsink'
    )
    cap = cv2.VideoCapture(GSTREAMER_PIPELINE, cv2.CAP_GSTREAMER)

    # Prefer GStreamer/OpenCV capture when available, otherwise try Picamera2 fallback.
    use_picam = False
    picam2 = None

    if cap.isOpened():
        print("Successfully loaded YOLO model and opened camera via GStreamer.")
        print("Point the camera at some objects (pen, phone, cup).")
        print("Press Ctrl+C to stop the script.")
    else:
        print("GStreamer/OpenCV capture unavailable. Attempting Picamera2 fallback.")
        try:
            from picamera2 import Picamera2
            picam2 = Picamera2()
            # Use a preview configuration for continuous captures
            config = picam2.create_preview_configuration(main={"size": (640, 480)})
            picam2.configure(config)
            picam2.start()
            use_picam = True
            print("Picamera2 initialized and camera started (fallback).")
            print("Point the camera at some objects (pen, phone, cup).")
            print("Press Ctrl+C to stop the script.")
        except Exception as e:
            print(f"Picamera2 fallback failed: {e}")
            print("Error: Cannot open camera using GStreamer pipeline, and Picamera2 fallback failed. Check system configuration.")
            raise SystemExit(1)

    import argparse
    parser = argparse.ArgumentParser(description='YOLOv8 live detection (GStreamer or Picamera2 fallback)')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--display', action='store_true', help='Show an annotated window of detection overlays')
    parser.add_argument('--save-dir', type=str, default=None, help='Directory to save annotated frames (optional)')
    parser.add_argument('--save-on-detect', action='store_true', help='Only save frames when at least one detection is present')
    parser.add_argument('--http-stream', action='store_true', help='Serve MJPEG stream of annotated frames at /stream')
    parser.add_argument('--http-port', type=int, default=8080, help='Port for HTTP MJPEG stream')
    args = parser.parse_args()

    # If HTTP streaming is requested, start a simple MJPEG server in a background thread
    if args.http_stream:
        class _MJPEGHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path != '/stream':
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header('Age', '0')
                self.send_header('Cache-Control', 'no-cache, private')
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
                self.end_headers()
                try:
                    while True:
                        global latest_frame_jpeg
                        if latest_frame_jpeg is None:
                            time.sleep(0.05)
                            continue
                        self.wfile.write(b'--FRAME\r\n')
                        self.send_header('Content-Type', 'image/jpeg')
                        self.send_header('Content-Length', str(len(latest_frame_jpeg)))
                        self.end_headers()
                        self.wfile.write(latest_frame_jpeg)
                        self.wfile.write(b'\r\n')
                        time.sleep(0.05)
                except Exception:
                    # Client disconnected or server shutting down
                    return

        def _start_mjpeg_server(port):
            with socketserver.ThreadingTCPServer(('', port), _MJPEGHandler) as httpd:
                httpd.allow_reuse_address = True
                httpd.serve_forever()

        server_thread = threading.Thread(target=_start_mjpeg_server, args=(args.http_port,), daemon=True)
        server_thread.start()
        print(f"HTTP MJPEG stream started on port {args.http_port} — open http://<pi-ip>:{args.http_port}/stream in your browser")
    try:
        # --- Main Loop ---
        start_time = time.time()
        frame_count = 0

        while True:
            # Capture frame-by-frame (use Picamera2 if OpenCV/GStreamer is unavailable)
            if use_picam:
                frame = picam2.capture_array("main")
            else:
                ret, frame = cap.read()
                if not ret:
                    print("Can't receive frame (stream end?). Exiting ...")
                    break

            frame_count += 1

            # --- Process and Report Detections ---
            if args.display or args.save_dir:
                detections, results_list = process_frame(model, frame, conf_thresh=args.conf, return_results=True)
            else:
                detections = process_frame(model, frame, conf_thresh=args.conf)
                results_list = None

            for label, conf in detections:
                print(f"Detected: {label} (Confidence: {conf:.2f})")

            # --- Optional: draw overlays and show/save frames ---
            if args.display or args.save_dir:
                # Draw boxes from results_list when possible
                def draw_overlays(img, results, conf_thresh=args.conf):
                    drew_any = False
                    for res in results:
                        names = getattr(res, 'names', {})
                        for box in getattr(res, 'boxes', []):
                            try:
                                conf = float(box.conf.cpu().numpy()[0])
                            except Exception:
                                continue
                            if conf < conf_thresh:
                                continue
                            try:
                                cls_id = int(box.cls.cpu().numpy()[0])
                                label = names.get(cls_id, str(cls_id))
                            except Exception:
                                label = 'obj'
                            # Try to get coordinates in (x1,y1,x2,y2)
                            coords = None
                            try:
                                # Some box objects expose .xyxy
                                coords = box.xyxy.cpu().numpy()[0]
                            except Exception:
                                try:
                                    # Some implementations expose .xyxy as attribute on the boxes container
                                    coords = box.xyxy[0].cpu().numpy()
                                except Exception:
                                    coords = None
                            if coords is None:
                                continue
                            x1, y1, x2, y2 = map(int, coords.tolist())
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            cv2.putText(img, f"{label} {conf:.2f}", (x1, max(15, y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                            drew_any = True
                    return drew_any

                if results_list:
                    # Work on a copy to avoid mutating original frame used elsewhere
                    vis = frame.copy()
                    drew = draw_overlays(vis, results_list)

                    # If HTTP streaming is enabled, encode the current annotated frame
                    if args.http_stream:
                        try:
                            ret, jpeg = cv2.imencode('.jpg', vis)
                            if ret:
                                latest_frame_jpeg = jpeg.tobytes()
                        except Exception:
                            pass

                    if args.display:
                        cv2.imshow('YOLO overlay', vis)
                        # waitKey required for window to update
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            print('User requested exit (q pressed).')
                            break

                    if args.save_dir:
                        import os, time
                        should_save = True
                        if args.save_on_detect and not drew:
                            should_save = False
                        if should_save:
                            ts = int(time.time() * 1000)
                            fname = os.path.join(args.save_dir, f"frame_{ts}.jpg")
                            cv2.imwrite(fname, vis)
                            print(f"Saved annotated frame to {fname}")

            # Add a short delay to keep the print output manageable
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nScript manually stopped by user.")
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}")

    finally:
        # --- Cleanup ---
        if 'cap' in locals() and cap.isOpened():
            cap.release()
        if 'picam2' in locals() and picam2 is not None:
            try:
                picam2.stop()
            except Exception:
                pass
        print("Vision pipeline finished and resources released.")


if __name__ == '__main__':
    main()