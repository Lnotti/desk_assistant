from picamera2 import Picamera2
import time

try:
    # Initialize the Picamera2 object
    picam2 = Picamera2()

    # Configure for still capture (fastest initialization)
    config = picam2.create_still_configuration(main={"size": (640, 480)})
    picam2.configure(config)

    # Start the camera and wait a moment for auto-exposure
    picam2.start()
    time.sleep(2)  # Wait for sensor to stabilize

    # Capture a single image (it doesn't need to be saved)
    # If this line runs without error, the camera works!
    picam2.capture_array("main")

    print("SUCCESS: Picamera2 successfully accessed the camera.")

except Exception as e:
    print(f"FAILURE: Picamera2 could not access the camera.")
    print(f"Error details: {e}")

finally:
    if 'picam2' in locals() and picam2.started:
        picam2.stop()
    print("Camera test finished.")

