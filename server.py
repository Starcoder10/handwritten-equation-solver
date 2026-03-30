import base64
import os
import tempfile
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from inference import EquationSolver

app = FastAPI(title="Handwritten Equation Solver API")

# Initialize the model (will load on startup)
MODEL_PATH = "saved_models/CNN_best.keras"
solver = None


@app.on_event("startup")
def load_model():
    global solver
    if os.path.exists(MODEL_PATH):
        solver = EquationSolver(MODEL_PATH)
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print(f"Warning: Model not found at {MODEL_PATH}. Inference will fail.")


class SolveRequest(BaseModel):
    image_base64: str  # Base64 encoded PNG image from the canvas


@app.post("/api/solve")
async def solve_equation(req: SolveRequest):
    global solver
    if not solver:
        raise HTTPException(status_code=500, detail="Model not loaded on server.")

    try:
        # Decode base64 image
        header, encoded = req.image_base64.split(",", 1)
        image_data = base64.b64decode(encoded)

        # Convert to numpy array and read with OpenCV
        np_arr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Could not decode image.")

        # Save to temp file for the solver (inference.py expects a file path)
        fd, tmp_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        cv2.imwrite(tmp_path, img)

        # Run inference
        result = solver.solve_image(tmp_path, visualise=False)

        # Cleanup temp file
        try:
            os.remove(tmp_path)
        except Exception:
            pass

        if "error" in result:
            return {"error": result["error"]}

        return {
            "expression": result["expression"],
            "result": str(result["result"])
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# Mount the static directory to serve HTML/JS/CSS
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def serve_index():
    return FileResponse("static/index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
