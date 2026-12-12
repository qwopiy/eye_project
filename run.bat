python -m venv .venv
call .venv\Scripts\activate
pip install numpy pillow opencv-python onnxruntime mediapipe scipy
pip install torch torchvision onnx ultralytics

Invoke-WebRequest -Uri https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task -OutFile face_landmarker.task

@echo off
:menu
cls
echo 1. Start efficentnet 
echo 2. Start mobilenet
echo 3. Start yolov8_cls
echo.

choice /c 123 /n /m "Select an option (1-3): "

:: Check errorlevel in descending order (3, then 2, then 1)
if errorlevel 3 goto yolov8_cls
if errorlevel 2 goto mobilenet
if errorlevel 1 goto efficientnet

:efficientnet
echo Starting EfficientNet...
python scripts/05_runtime_head.py --onnx models/efficientnet_b0_v1_112.onnx --landmarker face_landmarker.task --show
exit /b

:mobilenet
echo Starting MobileNet...
python scripts/05_runtime_head.py --onnx models/mobilenetv3s_v1_112.onnx --landmarker face_landmarker.task --show
exit /b

:yolov8_cls
echo Starting YOLOv8...
python scripts/05_runtime_head.py --onnx models/yolov8n_v1_112.onnx --landmarker face_landmarker.task --show
exit /b