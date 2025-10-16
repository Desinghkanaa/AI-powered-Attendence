from flask import Flask, jsonify, render_template, Response
import csv, os, cv2, numpy as np, face_recognition
from datetime import datetime

app = Flask(__name__)

ATTENDANCE_FILE = "attendance.csv"
# IMPORTANT: Update this path to be relative or correctly set for your environment
KNOWN_FACES_PATH = r'C:\Users\Desingh Kannan\OneDrive\Desktop\Face detection\Faces'

# Load known faces
images = []
person_names = []
for file in os.listdir(KNOWN_FACES_PATH):
    # Ensure the file is an image and handle loading errors
    try:
        img = cv2.imread(os.path.join(KNOWN_FACES_PATH, file))
        if img is not None:
            images.append(img)
            person_names.append(os.path.splitext(file)[0])
    except Exception as e:
        print(f"Error loading image {file}: {e}")

# Pre-encode faces (handling cases where no face is found in an image)
encoded_faces = []
for i in images:
    encodings = face_recognition.face_encodings(cv2.cvtColor(i, cv2.COLOR_BGR2RGB))
    if len(encodings) > 0:
        encoded_faces.append(encodings[0])

# ---- Helper Functions ----

def mark_attendance(name):
    now = datetime.now()
    # Check if header needs to be written (and write date header)
    if not os.path.exists(ATTENDANCE_FILE) or os.path.getsize(ATTENDANCE_FILE) == 0:
        with open(ATTENDANCE_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "Time"]) # Added Date header
    
    # Check if the student is already marked today to prevent duplicate entries
    today_date_str = now.strftime("%Y-%m-%d")
    is_already_marked = False
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, newline='') as f:
            reader = csv.reader(f)
            next(reader, None) # Skip header
            for row in reader:
                if len(row) >= 2 and row[0].upper() == name.upper() and row[1] == today_date_str:
                    is_already_marked = True
                    break

    if not is_already_marked:
        with open(ATTENDANCE_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([name, today_date_str, now.strftime("%H:%M:%S")])
        print(f"Attendance marked for {name} on {today_date_str}.")
    else:
        print(f"{name} already marked present today.")

# ---- API Routes ----

@app.route("/students")
def get_students():
    """Return list of all students and attendance marked today."""
    
    # 1. Determine today's date string for comparison
    today_date_str = datetime.now().strftime("%Y-%m-%d")
    
    today_attendance = set()
    
    # 2. Read all records and filter by today's date
    if os.path.exists(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, newline='') as f:
            # Explicitly use reader and skip header, as DictReader can be tricky if file is empty
            reader = csv.reader(f)
            header = next(reader, None)
            
            # Assuming format: [Name, Date, Time]
            for row in reader:
                if len(row) >= 2 and row[1] == today_date_str:
                    today_attendance.add(row[0].upper()) # Store name in uppercase for matching

    total_students = len(person_names)
    
    # Convert set back to list of names marked today
    marked_list = list(today_attendance)
    
    return jsonify({
        "total_students": total_students,
        "students": person_names,
        "marked": marked_list
    })

@app.route("/video_feed")
def video_feed():
    """Return video stream with face detection"""
    def gen_frames():
        # Ensure only one instance of the capture is running at a time
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
             print("Error: Could not open video stream.")
             return # Prevents infinite loop if camera fails
             
        while True:
            success, frame = cap.read()
            if not success:
                # If frame reading failed, release the capture and break
                cap.release()
                break
                
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces_cur = face_recognition.face_locations(rgb_frame)
            encodes_cur = face_recognition.face_encodings(rgb_frame, faces_cur)
            
            for encode, loc in zip(encodes_cur, faces_cur):
                matches = face_recognition.compare_faces(encoded_faces, encode)
                dist = face_recognition.face_distance(encoded_faces, encode)
                
                if not matches or min(dist) > 0.6: # Optional: Add distance threshold check
                     name = "UNKNOWN"
                else:
                    idx = np.argmin(dist)
                    name = person_names[idx].upper()
                    mark_attendance(name)
                    
                # Drawing the box and text
                y1, x2, y2, x1 = loc
                # Scale rectangle coordinates back up if needed, though usually not necessary here
                
                # Use red for UNKNOWN, green for identified
                color = (0, 0, 255) if name == "UNKNOWN" else (0, 255, 0)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                
            _, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
                   
        cap.release() # Ensure camera resource is released when stream stops

    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/")
def home():
    # Renders the frontend dashboard
    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)
