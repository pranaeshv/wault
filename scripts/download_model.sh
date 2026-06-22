#!/usr/bin/env bash
# Download the MediaPipe FaceLandmarker model (~3.7 MB) required by the
# Tasks API. Run once after installing requirements.
set -e
mkdir -p models
URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
echo "Downloading face_landmarker.task ..."
curl -sL -o models/face_landmarker.task "$URL"
echo "Saved to models/face_landmarker.task ($(wc -c < models/face_landmarker.task) bytes)"
