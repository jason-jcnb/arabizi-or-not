# Arabizi or Not? Language Identification for Lebanese Code-Switched Messages
# Programming for AI and ML, USJ ESIB. Authors: Jason Bader, Imad El Murr
"""demo web servver: loads both saved CNNs with torch.load and serves the page.
Run from the project folder:  uvicorn demo.server:app --port 8000
then open http://localhost:8000
"""
import os

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from arabizi.data import LABELS, clean_text
from arabizi.models import CNNModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATHS = {
    "no_splice": os.path.join(ROOT, "results", "demo_cnn_no_splice.pt"),
    "splice": os.path.join(ROOT, "results", "demo_cnn_splice.pt"),
}


class PredictRequest(BaseModel):
    text: str


class DemoService:
    def __init__(self, paths):
        self.__models = {name: CNNModel.load(path) for name, path in paths.items()}

    def predict(self, text):
        cleaned = clean_text(text)
        if not cleaned:
            return {}
        answer = {}
        for name, model in self.__models.items():
            probabilities = model.predict_probabilities([cleaned])[0]
            answer[name] = {label: round(probabilities[index].item(), 4) for index, label in enumerate(LABELS)}
        return answer


app = FastAPI()
service = DemoService(MODEL_PATHS)


@app.get("/")
def page():
    return FileResponse(os.path.join(ROOT, "demo", "index.html"))


@app.post("/predict")
def predict(request: PredictRequest):
    return service.predict(request.text)