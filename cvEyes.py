"""Run the webcam prototype or demonstrate its output with fictional values."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent
# Keras sorts the FER2013 class folders alphabetically during training.
EXPRESSION_LABELS = ("Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise")
WINDOW_TITLE = "AI Roast Bot"


def load_models(model_dir):
    paths = [model_dir / name for name in ("emotion_model.keras", "age_gender_model.keras")]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise SystemExit("Missing local model files:\n  " + "\n  ".join(missing) + "\nSee README.md.")

    import keras

    return tuple(keras.models.load_model(path, compile=False) for path in paths)


def predict_face(face, expression_model, age_gender_model):
    import cv2
    import numpy as np

    resized = cv2.resize(face, (48, 48))
    inputs = resized.astype("float32")[None, :, :, None] / 255.0
    scores = expression_model(inputs, training=False).numpy()[0]
    age, gender = age_gender_model(inputs, training=False)
    return (
        EXPRESSION_LABELS[int(np.argmax(scores))],
        round(float(age.numpy()[0, 0]) * 100),
        "M" if float(gender.numpy()[0, 0]) > 0.5 else "F",
    )


def format_overlay(expression, age, category):
    return f"{expression} | age estimate {age} | class {category}"


def run_webcam(args):
    expression_model, age_gender_model = load_models(args.model_dir)

    import cv2

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise SystemExit("OpenCV could not load its bundled frontal-face cascade.")

    if args.roast:
        from insult import roast

    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise SystemExit(f"Camera {args.camera} could not open. Check camera permissions or try another index.")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit(f"Camera {args.camera} stopped returning frames.")

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = sorted(detector.detectMultiScale(gray, 1.3, 5), key=lambda box: box[2] * box[3], reverse=True)
            primary_expression = None
            for x, y, width, height in faces:
                face = gray[y:y + height, x:x + width]
                expression, age, category = predict_face(face, expression_model, age_gender_model)
                if primary_expression is None:
                    primary_expression = expression
                cv2.rectangle(frame, (x, y), (x + width, y + height), (76, 222, 164), 2)
                cv2.putText(frame, format_overlay(expression, age, category), (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (76, 222, 164), 2)

            cv2.imshow(WINDOW_TITLE, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("r") and args.roast and primary_expression is not None:
                roast(primary_expression, speak=args.speak)
    finally:
        camera.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sample", action="store_true", help="Show a scripted example with no dependencies.")
    mode.add_argument("--check-models", action="store_true", help="Run both local models on a blank synthetic crop.")
    parser.add_argument("--model-dir", type=Path, default=ROOT, help="Directory holding the two .keras files.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default 0).")
    parser.add_argument("--roast", action="store_true", help="Enable Ollama generation when you press R.")
    parser.add_argument("--speak", action="store_true", help="Read the generated line aloud (requires --roast).")
    args = parser.parse_args()

    if args.speak and not args.roast:
        parser.error("--speak requires --roast")
    if args.roast and (args.sample or args.check_models):
        parser.error("--roast requires webcam mode")
    if args.sample:
        print("Scripted sample with fictional labels")
        print(format_overlay("Surprise", 24, "M"))
        print('Example roast: "That face says you just learned the syllabus has a sequel."')
    elif args.check_models:
        expression_model, age_gender_model = load_models(args.model_dir)
        import numpy as np

        result = predict_face(np.zeros((48, 48), dtype=np.uint8), expression_model, age_gender_model)
        print("Both checkpoints ran on a blank crop. Outputs below are a smoke check.")
        print(format_overlay(*result))
    else:
        run_webcam(args)


if __name__ == "__main__":
    main()
