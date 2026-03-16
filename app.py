from flask import Flask, request, jsonify, render_template, redirect, url_for
from ultralytics import YOLO
import base64
import cv2
import numpy as np

app = Flask(__name__)

model = YOLO('D:\\bone-fracture-ml\\runs\\detect\\train2\\weights\\best.pt')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/login')
def login():
    return render_template('login.html')


@app.route('/signup')
def signup():
    return render_template('signup.html')


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    file = request.files['file']
    img_bytes = file.read()
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    results = model.predict(source=img, conf=0.25, verbose=False)

    annotated = results[0].plot()
    _, buffer = cv2.imencode('.jpg', annotated)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    boxes = results[0].boxes
    detections = []
    for box in boxes:
        detections.append({
            'confidence': f"{float(box.conf[0]):.1%}",
            'x1': round(float(box.xyxy[0][0])),
            'y1': round(float(box.xyxy[0][1])),
            'x2': round(float(box.xyxy[0][2])),
            'y2': round(float(box.xyxy[0][3]))
        })

    return jsonify({
        'image': img_base64,
        'detections': detections,
        'fracture_found': len(detections) > 0,
        'count': len(detections)
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)





# from flask import Flask, request, jsonify, render_template, send_from_directory
# from ultralytics import YOLO
# import base64
# import cv2
# import numpy as np
# import os

# app = Flask(__name__)

# model = YOLO('D:\\bone-fracture-ml\\runs\\detect\\train2\\weights\\best.pt')

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     if 'file' not in request.files:
#         return jsonify({'error': 'No file uploaded'})

#     file = request.files['file']
#     img_bytes = file.read()
#     nparr = np.frombuffer(img_bytes, np.uint8)
#     img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

#     results = model.predict(source=img, conf=0.25, verbose=False)

#     annotated = results[0].plot()
#     _, buffer = cv2.imencode('.jpg', annotated)
#     img_base64 = base64.b64encode(buffer).decode('utf-8')

#     boxes = results[0].boxes
#     detections = []
#     for box in boxes:
#         detections.append({
#             'confidence': f"{float(box.conf[0]):.1%}",
#             'x1': round(float(box.xyxy[0][0])),
#             'y1': round(float(box.xyxy[0][1])),
#             'x2': round(float(box.xyxy[0][2])),
#             'y2': round(float(box.xyxy[0][3]))
#         })

#     return jsonify({
#         'image': img_base64,
#         'detections': detections,
#         'fracture_found': len(detections) > 0,
#         'count': len(detections)
#     })

# if __name__ == '__main__':
#     app.run(debug=True, port=5000)