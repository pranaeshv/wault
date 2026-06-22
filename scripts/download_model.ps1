# Download the MediaPipe FaceLandmarker model (~3.7 MB). Run once after install.
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force models | Out-Null
$url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
Write-Host "Downloading face_landmarker.task ..."
Invoke-WebRequest -Uri $url -OutFile "models/face_landmarker.task"
Write-Host "Saved to models/face_landmarker.task"
