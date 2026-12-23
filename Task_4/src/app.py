"""FastAPI service: POST /predict. Run: uvicorn app:app"""
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from fastapi import FastAPI
from pydantic import BaseModel, StringConstraints
from transformers import pipeline

MODEL_DIR = os.getenv("MODEL_DIR", str(Path(__file__).parent / "model"))
models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    models["clf"] = pipeline("text-classification", model=MODEL_DIR)  # loaded once
    yield
    models.clear()

app = FastAPI(title="Feedback sentiment API", lifespan=lifespan)

class Request(BaseModel):
    # empty or whitespace-only text fails validation -> 422
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

@app.post("/predict")
def predict(req: Request):
    result = models["clf"](req.text, truncation=True, max_length=128)[0]
    return {"label": result["label"], "confidence": round(result["score"], 4)}
