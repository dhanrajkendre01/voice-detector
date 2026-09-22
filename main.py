from fastapi import FastAPI, UploadFile
from fastapi.responses import FileResponse
from transformers import pipeline
import shutil
import os
import threading
import torch

# Reduce PyTorch CPU memory/thread overhead
torch.set_num_threads(1)

app = FastAPI()
@app.get("/")
def home():
    return FileResponse("index.html")

detector = pipeline(
    "audio-classification",
    model="MelodyMachine/Deepfake-audio-detection-v2",
    device=-1
)

# Allow only one detection at a time
detect_lock = threading.Lock()


@app.post("/detect")
async def detect(file: UploadFile):

    temp_file = "temp.wav"

    try:
        # Save uploaded audio
        with open(temp_file, "wb") as f:
            shutil.copyfileobj(file.file, f)

        # Run only one model inference at a time
        with detect_lock:
            result = detector(temp_file)

        return {"result": result}

    finally:
        # Delete temporary audio file
        if os.path.exists(temp_file):
            os.remove(temp_file)