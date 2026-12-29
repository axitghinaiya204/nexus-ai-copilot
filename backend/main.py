from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

app = FastAPI(title="NEXUS AI Backend")

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

@app.get("/")
def serve_home():
    return FileResponse(FRONTEND_DIR / "index.html")

@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "app": "NEXUS AI",
        "message": "FastAPI backend successfully connected!"
    }
