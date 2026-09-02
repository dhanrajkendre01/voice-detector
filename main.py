from fastapi import FastAPI, UploadFile
from transformers import pipeline
import shutil

app = FastAPI()

detector = pipeline(
    "audio-classification",
    model="MelodyMachine/Deepfake-audio-detection-V2"
)

@app.post("/detect")
async def detect(file: UploadFile):
    with open("temp.wav", "wb") as f:
        shutil.copyfileobj(file.file, f)

    result = detector("temp.wav")

    return {"result": result}