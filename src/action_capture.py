import cv2
import os
import time
import csv
from datetime import datetime

# ✅ Create "captured" folder if it doesn’t exist
if not os.path.exists("captured"):
    os.makedirs("captured")

# ✅ CSV log file path
log_file = "captured/action_log.csv"

# ✅ Create CSV with header if it doesn’t exist
if not os.path.exists(log_file):
    with open(log_file, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Filename", "Type"])  # Add "Type" column


def main():
    # Open webcam
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("❌ Error: Could not open webcam.")
        return

    print("✅ Action capture started. Press 'q' to quit.")

    # Video settings
    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    fps = 20.0  # frames per second

    # Read the first frame
    ret, prev_frame = cap.read()
    if not ret:
        print("❌ Could not read first frame.")
        return

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    recording = False
    out = None
    record_start_time = None

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame.")
            break

        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Compute difference between current and previous frame
        diff = cv2.absdiff(prev_gray, gray)

        # Threshold the difference (highlight motion)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)

        # Find contours (motion areas)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        motion_detected = False

        for contour in contours:
            if cv2.contourArea(contour) > 500:  # Ignore small movement
                (x, y, w, h) = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                motion_detected = True

        # If motion is detected, start recording video
        if motion_detected and not recording:
            filename = f"captured/video_{int(time.time())}.avi"
            out = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'XVID'), fps, (frame_width, frame_height))
            record_start_time = time.time()
            recording = True
            print(f"🎥 Recording started: {filename}")

            # Log start of recording
            with open(log_file, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), filename, "Video"])

        # Write frames if recording
        if recording:
            out.write(frame)

            # Stop recording after 10 seconds
            if time.time() - record_start_time > 10:
                recording = False
                out.release()
                print("🛑 Recording stopped.")

        # Show video with rectangles
        cv2.imshow("Action Capture", frame)

        # Update previous frame
        prev_gray = gray

        # Exit when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if recording:
        out.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
