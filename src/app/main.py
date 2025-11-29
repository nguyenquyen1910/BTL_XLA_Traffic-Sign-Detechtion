from flask import Flask, render_template, request, jsonify, send_from_directory
from pathlib import Path
import cv2
import numpy as np
import traceback
import sys


# Config
PROJECT_ROOT = Path(__file__).parent.parent.parent

MODEL_DIR = PROJECT_ROOT / "src/models"
CNN_MODEL_PATH = MODEL_DIR / "best_model_optimal.keras"
META_DIR = PROJECT_ROOT / "data" / "raw" / "Meta"

# CNN model only
MODEL_TYPE = "cnn"

# CNN model expects 32x32 RGB images
TARGET_SIZE = (32, 32)

CLASS_NAMES_VI = {
    0: "Giới hạn tốc độ 20 km/h",
    1: "Giới hạn tốc độ 30 km/h",
    2: "Giới hạn tốc độ 50 km/h",
    3: "Giới hạn tốc độ 60 km/h",
    4: "Giới hạn tốc độ 70 km/h",
    5: "Giới hạn tốc độ 80 km/h",
    6: "Hết giới hạn tốc độ 80 km/h",
    7: "Giới hạn tốc độ 100 km/h",
    8: "Giới hạn tốc độ 120 km/h",
    9: "Cấm vượt",
    10: "Cấm vượt đối với xe trên 3.5 tấn",
    11: "Quyền ưu tiên tại giao lộ",
    12: "Đường ưu tiên",
    13: "Nhường đường",
    14: "Dừng lại",
    15: "Cấm tất cả các loại xe",
    16: "Cấm xe trên 3.5 tấn",
    17: "Cấm vào",
    18: "Cảnh báo chung",
    19: "Đường cong nguy hiểm bên trái",
    20: "Đường cong nguy hiểm bên phải",
    21: "Đường cong kép",
    22: "Đường gồ ghề",
    23: "Đường trơn trượt",
    24: "Đường hẹp bên phải",
    25: "Công trường",
    26: "Đèn tín hiệu giao thông",
    27: "Người đi bộ",
    28: "Trẻ em băng qua",
    29: "Xe đạp băng qua",
    30: "Cảnh báo băng tuyết",
    31: "Động vật hoang dã băng qua",
    32: "Hết giới hạn tốc độ và cấm vượt",
    33: "Rẽ phải phía trước",
    34: "Rẽ trái phía trước",
    35: "Chỉ đi thẳng",
    36: "Đi thẳng hoặc rẽ phải",
    37: "Đi thẳng hoặc rẽ trái",
    38: "Giữ bên phải",
    39: "Giữ bên trái",
    40: "Vòng xoay bắt buộc",
    41: "Hết cấm vượt",
    42: "Hết cấm vượt đối với xe trên 3.5 tấn",
}

CLASS_NAMES = {
    0: "Speed limit 20",
    1: "Speed limit 30",
    2: "Speed limit 50",
    3: "Speed limit 60",
    4: "Speed limit 70",
    5: "Speed limit 80",
    6: "End of speed limit 80",
    7: "Speed limit 100",
    8: "Speed limit 120",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End of speed + passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons",
}

_cnn_model = None


def load_cnn_model():
    global _cnn_model

    if _cnn_model is None:
        try:
            try:
                import keras

                print("Attempting to load with standalone Keras...")
                _cnn_model = keras.models.load_model(
                    str(CNN_MODEL_PATH), compile=False, safe_mode=False
                )
                print("CNN model loaded successfully with standalone Keras!")
            except Exception as keras_error:
                print(f"Standalone Keras load failed: {keras_error}")

                try:
                    import tensorflow as tf

                    print("Attempting to load with TensorFlow Keras...")
                    _cnn_model = tf.keras.models.load_model(
                        str(CNN_MODEL_PATH), compile=False, safe_mode=False
                    )
                    print("CNN model loaded successfully with TensorFlow Keras!")
                except Exception as tf_error:
                    print(f"TensorFlow Keras load failed: {tf_error}")
                    raise Exception(
                        f"Both standalone Keras and TensorFlow Keras failed to load model.\n"
                        f"Keras error: {keras_error}\n"
                        f"TensorFlow error: {tf_error}\n"
                        f"Model was likely trained with Keras 3.x. Please ensure Keras 3.x is installed."
                    )
        except Exception as e:
            error_traceback = traceback.format_exc()
            print(error_traceback)
            print(f"Error loading CNN model: {e}")
            raise

    return _cnn_model


def load_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    nparr = np.frombuffer(image_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Khong the decode anh")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return img_rgb


def preprocess_image_for_cnn(image: np.ndarray) -> np.ndarray:
    """
    Preprocess image for CNN model:
    - Resize to 32x32
    - Keep RGB (3 channels)
    - Normalize to [0, 1]
    """
    # Resize to target size
    img_resized = cv2.resize(image, TARGET_SIZE, interpolation=cv2.INTER_AREA)

    # Ensure RGB format (3 channels)
    if len(img_resized.shape) == 2:
        # Grayscale to RGB
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_GRAY2RGB)
    elif img_resized.shape[2] == 4:
        # RGBA to RGB
        img_resized = cv2.cvtColor(img_resized, cv2.COLOR_RGBA2RGB)
    elif img_resized.shape[2] == 3:
        # Already RGB, ensure it's in RGB format (not BGR)
        if image.dtype == np.uint8:
            # Assume input is already RGB from load_image_from_bytes
            pass

    # Normalize to [0, 1]
    if img_resized.max() > 1.0:
        img_resized = img_resized.astype(np.float32) / 255.0

    return img_resized


def predict_with_cnn(image: np.ndarray) -> dict:
    model = load_cnn_model()

    # Preprocess image for CNN
    img_processed = preprocess_image_for_cnn(image)

    # Add batch dimension: (96, 96, 3) -> (1, 96, 96, 3)
    img_batch = np.expand_dims(img_processed, axis=0)

    # Predict
    predictions = model.predict(img_batch, verbose=0)
    probabilities = predictions[0]

    # Get predicted class
    predicted_class_idx = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_class_idx])

    return {
        "class_id": predicted_class_idx,
        "class_name": CLASS_NAMES.get(
            predicted_class_idx, f"Class {predicted_class_idx}"
        ),
        "class_name_vi": CLASS_NAMES_VI.get(
            predicted_class_idx, f"Biển báo {predicted_class_idx}"
        ),
        "confidence": confidence,
    }


def predict_image(image: np.ndarray) -> dict:
    return predict_with_cnn(image)


app = Flask(
    __name__,
    template_folder=str(PROJECT_ROOT / "src/app"),
    static_folder=str(PROJECT_ROOT / "src/app" / "static"),
)


# CORS headers
@app.after_request
def after_request(response):
    response.headers.add("Access-Control-Allow-Origin", "*")
    response.headers.add("Access-Control-Allow-Headers", "Content-Type,Authorization")
    response.headers.add("Access-Control-Allow-Methods", "GET,PUT,POST,DELETE,OPTIONS")
    return response


# Load model khi start
print(f"\nModel type: {MODEL_TYPE}")
try:
    load_cnn_model()
    print("CNN model loaded at startup")
except Exception as e:
    print(f"CNN model will be loaded on first request: {e}")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200

    print(f"Received {request.method} request to /predict")
    print(f"Content-Type: {request.content_type}")
    print(f"Files: {list(request.files.keys())}")

    try:
        if _cnn_model is None:
            load_cnn_model()

        if "image" not in request.files:
            return jsonify({"success": False, "error": "No image provided"}), 400

        file = request.files["image"]
        if file.filename == "":
            return jsonify({"success": False, "error": "No file selected"}), 400

        image_bytes = file.read()
        image_np = load_image_from_bytes(image_bytes)
        result = predict_image(image_np)

        return jsonify({"success": True, "result": result})

    except Exception as e:
        error_traceback = traceback.format_exc()
        print(f"ERROR in /predict:")
        print(error_traceback)
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        return (
            jsonify(
                {"success": False, "error": str(e), "error_type": type(e).__name__}
            ),
            500,
        )


@app.route("/meta/<int:class_id>")
def get_meta_image(class_id):
    meta_image_path = META_DIR / f"{class_id}.png"
    if meta_image_path.exists():
        return send_from_directory(str(META_DIR), f"{class_id}.png")
    else:
        return jsonify({"error": "Image not found"}), 404


@app.route("/health")
def health():
    model_loaded = _cnn_model is not None
    return jsonify(
        {"status": "ok", "model_type": MODEL_TYPE, "model_loaded": model_loaded}
    )


@app.route("/test", methods=["GET", "POST"])
def test():
    return jsonify(
        {
            "method": request.method,
            "url": request.url,
            "path": request.path,
            "status": "ok",
        }
    )


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000, use_reloader=False)
