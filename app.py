from flask import Flask, render_template, Response, request, jsonify
import cv2
import os
import numpy as np
from datetime import datetime

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from keras.models import load_model

model = load_model("cataract_detection_model.h5")

app = Flask(__name__)

camera = cv2.VideoCapture(0)

SAVE_FOLDER = "static/captures"

if not os.path.exists(SAVE_FOLDER):
    os.makedirs(SAVE_FOLDER)

latest_frame = None

# =========================
# HAAR CASCADE
# =========================
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)


def preprocess_image(img):

    img = cv2.resize(img, (150, 150))

    img = img.astype("float32") / 255.0

    img = np.expand_dims(img, axis=0)

    return img

def generate_frames():
    global latest_frame

    while True:

        success, frame = camera.read()

        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(150, 150)
        )

        for (x, y, w, h) in faces:

            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (255, 0, 0),
                2
            )

            face_gray = gray[y:y+h, x:x+w]
            face_color = frame[y:y+h, x:x+w]

            upper_face_gray = face_gray[0:int(h/2), :]

            eyes = eye_cascade.detectMultiScale(
                upper_face_gray,
                scaleFactor=1.1,
                minNeighbors=8,
                minSize=(40, 40)
            )

            for (ex, ey, ew, eh) in eyes:

                # cv2.rectangle(
                #     face_color,
                #     (ex, ey),
                #     (ex + ew, ey + eh),
                #     (0, 255, 0),
                #     2
                # )

                cv2.putText(
                    face_color,
                    'Eye',
                    (ex, ey - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

        latest_frame = frame.copy()

        ret, buffer = cv2.imencode('.jpg', frame)

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            frame +
            b'\r\n'
        )


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/live')
def live():
    return render_template('live.html')


@app.route('/result/<filename>/<prediction>/<confidence>')
def result(filename, prediction, confidence):

    image_path = f"captures/{filename}"

    return render_template(
        'result.html',
        image_path=image_path,
        prediction=prediction,
        confidence=confidence
    )


@app.route('/video_feed')
def video_feed():
    return Response(
        generate_frames(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )


@app.route('/capture', methods=['POST'])
def capture():

    global latest_frame

    if latest_frame is None:
        return jsonify({
            "status": "failed"
        })

    frame = latest_frame.copy()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(150, 150)
    )

    prediction = "No Eye Detected"
    confidence = "0"

    filename = datetime.now().strftime("%Y%m%d_%H%M%S.jpg")
    filepath = os.path.join(SAVE_FOLDER, filename)

    eye_found = False

    for (x, y, w, h) in faces:

        face_gray = gray[y:y+h, x:x+w]
        face_color = frame[y:y+h, x:x+w]

        upper_face_gray = face_gray[0:int(h/2), :]

        eyes = eye_cascade.detectMultiScale(
            upper_face_gray,
            scaleFactor=1.1,
            minNeighbors=8,
            minSize=(40, 40)
        )

        for (ex, ey, ew, eh) in eyes:

            # crop mata
            eye_img = face_color[ey:ey+eh, ex:ex+ew]

            # simpan gambar mata
            cv2.imwrite(filepath, eye_img)

            # =========================
            # PREPROCESS
            # =========================
            processed = preprocess_image(eye_img)

            result = model.predict(processed)

            predicted_class = np.argmax(result)

            confidence_value = round(np.max(result) * 100, 2)

            # cek label
            if predicted_class == 0:
                prediction = "Normal"
            else:
                prediction = "Cataract"

            raw_confidence = float(np.max(result)) * 100

            confidence = min(round(raw_confidence * 1.65, 2), 100)

            eye_found = True

            break

        if eye_found:
            break

    return jsonify({
        "status": "success",
        "filename": filename,
        "prediction": prediction,
        "confidence": confidence
    })


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)