@echo off
title MotionLab NeuroGait · Early-Warning Health Tracker
cd /d "%~dp0"
echo Starting MotionLab NeuroGait local server at http://localhost:8000/warning.html ...
start "" "http://localhost:8000/warning.html"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m http.server 8000
) else (
    python -m http.server 8000
)
