from typing import Optional, List, Dict, Any
import os
import tempfile
from uuid import uuid4

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
)
from fastapi.responses import HTMLResponse, JSONResponse
from dotenv import load_dotenv
import fal_client

load_dotenv()  # loads FAL_KEY from .env

app = FastAPI()


# ---------- Simple HTML UI ----------

@app.get("/", response_class=HTMLResponse)
def index():
    return """
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8" />
  <title>SAM2 Smart Layering Demo</title>
  <style>
    body {
      font-family: system-ui, sans-serif;
      margin: 20px;
      max-width: 1100px;
    }
    #controls {
      margin-bottom: 10px;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    label {
      font-size: 14px;
    }
    #topRow {
      display: flex;
      flex-direction: row;
      align-items: center;
      gap: 8px;
    }
    #imageCanvas {
      border: 1px solid #ccc;
      cursor: crosshair;
      max-width: 100%;
      margin-top: 10px;
    }
    #status {
      margin-left: 8px;
      font-size: 14px;
    }
    #result {
      margin-top: 20px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 16px;
    }
    #result img {
      max-width: 100%;
      border: 1px solid #ccc;
    }
    h2, h3 {
      margin: 0 0 8px 0;
    }
    #objectLabel {
      margin-top: 8px;
      font-weight: 500;
      font-size: 14px;
    }
    #autoLayerControls {
      margin-top: 15px;
    }
    #autoLayersContainer {
      margin-top: 15px;
      border-top: 1px solid #ddd;
      padding-top: 10px;
    }
    #autoLayersList {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
      gap: 10px;
      margin-top: 8px;
    }
    .auto-layer-card {
      border: 1px solid #ccc;
      padding: 6px;
      font-size: 12px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .auto-layer-thumb {
      width: 100%;
      max-height: 160px;
      object-fit: contain;
      border: 1px solid #eee;
      background: #fafafa;
    }
    button {
      cursor: pointer;
    }
  </style>
</head>
<body>
  <h1>SAM2 + Florence-2 Smart Layering Demo</h1>

  <div id="controls">
    <div id="topRow">
      <label>Image URL:
        <input type="text" id="imageUrl" size="70"
          value="https://raw.githubusercontent.com/facebookresearch/segment-anything-2/main/notebooks/images/truck.jpg" />
      </label>
      <button id="loadImageBtn">Load from URL</button>
    </div>

    <div>
      <label>
        Or choose an image file:
        <input type="file" id="imageFile" accept="image/*" />
      </label>
    </div>

    <div>
      <strong>Instructions:</strong>
      <ul>
        <li>Either load from URL or pick a file.</li>
        <li>Drag a box over the image to segment that region (manual mode).</li>
        <li>Or click "Auto-detect layers" to propose object layers (smart mode).</li>
      </ul>
      <span id="status"></span>
    </div>
  </div>

  <canvas id="imageCanvas"></canvas>

  <div id="result">
    <div>
      <h2>Masked / Cutout (manual box)</h2>
      <img id="maskedImage" alt="Masked segmentation will appear here" />
    </div>
    <div>
      <h2>Raw Mask (manual box)</h2>
      <img id="rawImage" alt="Raw mask segmentation will appear here" />
    </div>
  </div>

  <div id="objectLabel"></div>

  <div id="autoLayerControls">
    <button id="autoLayersBtn">Auto-detect layers</button>
  </div>

  <div id="autoLayersContainer">
    <h2>Auto Layer Candidates</h2>
    <div id="autoLayersList"></div>
  </div>

  <script>
    const imageUrlInput = document.getElementById("imageUrl");
    const loadImageBtn = document.getElementById("loadImageBtn");
    const fileInput = document.getElementById("imageFile");
    const canvas = document.getElementById("imageCanvas");
    const ctx = canvas.getContext("2d");
    const statusEl = document.getElementById("status");
    const maskedImage = document.getElementById("maskedImage");
    const rawImage = document.getElementById("rawImage");
    const objectLabelEl = document.getElementById("objectLabel");

    const autoLayersBtn = document.getElementById("autoLayersBtn");
    const autoLayersList = document.getElementById("autoLayersList");

    let img = null;
    let uploadedFile = null; // keep reference to chosen file
    let isDrawing = false;
    let startX = 0;
    let startY = 0;

    function clearStatus() {
      statusEl.textContent = "";
    }

    function setStatus(text) {
      statusEl.textContent = text;
    }

    function drawBaseImage() {
      if (!img) return;
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
    }

    // Load image from URL into canvas
    loadImageBtn.addEventListener("click", () => {
      clearStatus();
      const url = imageUrlInput.value.trim();
      if (!url) {
        alert("Please enter an image URL.");
        return;
      }
      // Clear any previous uploaded file
      uploadedFile = null;
      fileInput.value = "";

      img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        drawBaseImage();
        setStatus("Image loaded from URL. Drag a box on the image to segment.");
      };
      img.onerror = () => {
        alert("Failed to load image. Check the URL or CORS.");
      };
      img.src = url;
    });

    // Load image from local file into canvas
    fileInput.addEventListener("change", (e) => {
      clearStatus();
      const file = e.target.files[0];
      if (!file) return;

      uploadedFile = file; // we keep this to send to backend later
      imageUrlInput.value = ""; // clear URL, we're using file now

      const fileUrl = URL.createObjectURL(file);
      img = new Image();
      img.onload = () => {
        drawBaseImage();
        setStatus("Image loaded from file. Drag a box on the image to segment.");
        URL.revokeObjectURL(fileUrl);
      };
      img.onerror = () => {
        alert("Failed to load local image.");
        URL.revokeObjectURL(fileUrl);
      };
      img.src = fileUrl;
    });

    // Mouse events to draw the selection box (manual SAM2)
    canvas.addEventListener("mousedown", (e) => {
      if (!img) return;
      const rect = canvas.getBoundingClientRect();
      startX = e.clientX - rect.left;
      startY = e.clientY - rect.top;
      isDrawing = true;
    });

    canvas.addEventListener("mousemove", (e) => {
      if (!isDrawing || !img) return;
      const rect = canvas.getBoundingClientRect();
      const currentX = e.clientX - rect.left;
      const currentY = e.clientY - rect.top;

      drawBaseImage();

      const w = currentX - startX;
      const h = currentY - startY;

      ctx.strokeStyle = "red";
      ctx.lineWidth = 2;
      ctx.strokeRect(startX, startY, w, h);
    });

    canvas.addEventListener("mouseup", (e) => {
      if (!isDrawing || !img) return;
      isDrawing = false;

      const rect = canvas.getBoundingClientRect();
      const endX = e.clientX - rect.left;
      const endY = e.clientY - rect.top;

      const x_min = Math.round(Math.min(startX, endX));
      const x_max = Math.round(Math.max(startX, endX));
      const y_min = Math.round(Math.min(startY, endY));
      const y_max = Math.round(Math.max(startY, endY));

      // Prepare multipart form data for /segment
      const fd = new FormData();
      fd.append("x_min", String(x_min));
      fd.append("y_min", String(y_min));
      fd.append("x_max", String(x_max));
      fd.append("y_max", String(y_max));

      const url = imageUrlInput.value.trim();
      if (uploadedFile) {
        fd.append("file", uploadedFile);
      } else if (url) {
        fd.append("image_url", url);
      } else {
        alert("No image selected. Load from URL or choose a file first.");
        return;
      }

      setStatus("Calling /segment with box...");
      objectLabelEl.textContent = "";

      fetch("/segment", {
        method: "POST",
        body: fd,
      })
        .then((res) => {
          if (!res.ok) {
            throw new Error("Backend error: " + res.statusText);
          }
          return res.json();
        })
        .then((data) => {
          setStatus("Segmentation complete.");
          if (data.segmented_image_url) {
            maskedImage.src = data.segmented_image_url;
          }
          if (data.raw_image_url) {
            rawImage.src = data.raw_image_url;
          }
          if (data.object_caption) {
            objectLabelEl.textContent = "Object: " + data.object_caption;
          } else {
            objectLabelEl.textContent = "Object: (no caption returned)";
          }
        })
        .catch((err) => {
          console.error(err);
          setStatus("Error: " + err.message);
          alert("Error calling /segment. Check console.");
        });
    });

    // Auto-detect layers (Florence-2 + SAM2)
    autoLayersBtn.addEventListener("click", () => {
      clearStatus();
      const fd = new FormData();

      const url = imageUrlInput.value.trim();
      if (uploadedFile) {
        fd.append("file", uploadedFile);
      } else if (url) {
        fd.append("image_url", url);
      } else {
        alert("No image selected. Load from URL or choose a file first.");
        return;
      }

      setStatus("Detecting layers...");
      autoLayersList.innerHTML = "";

      fetch("/auto-layers", {
        method: "POST",
        body: fd,
      })
        .then((res) => {
          if (!res.ok) {
            throw new Error("Backend error: " + res.statusText);
          }
          return res.json();
        })
        .then((data) => {
          setStatus("Auto-layer detection complete.");
          const candidates = data.candidates || [];
          if (!candidates.length) {
            autoLayersList.innerHTML = "<p>No layer candidates found.</p>";
            return;
          }

          autoLayersList.innerHTML = "";
          candidates.forEach((c, idx) => {
            const card = document.createElement("div");
            card.className = "auto-layer-card";

            const imgEl = document.createElement("img");
            imgEl.className = "auto-layer-thumb";
            imgEl.src = c.cutout_url;
            imgEl.alt = c.label || ("Layer " + (idx + 1));

            const labelEl = document.createElement("div");
            labelEl.textContent =
              (c.label || "object") +
              (typeof c.confidence === "number"
                ? ` (conf: ${c.confidence.toFixed(2)})`
                : "");

            const bboxEl = document.createElement("div");
            if (c.bbox) {
              bboxEl.textContent = `bbox: [${c.bbox.x_min}, ${c.bbox.y_min}, ${c.bbox.x_max}, ${c.bbox.y_max}]`;
            }

            card.appendChild(imgEl);
            card.appendChild(labelEl);
            card.appendChild(bboxEl);
            autoLayersList.appendChild(card);
          });
        })
        .catch((err) => {
          console.error(err);
          setStatus("Error: " + err.message);
          alert("Error calling /auto-layers. Check console.");
        });
    });
  </script>
</body>
</html>
    """


# ---------- Helper: turn uploaded bytes into a data URL for fal ----------

def _image_bytes_to_data_url(data: bytes, suffix: str = ".png") -> str:
    """
    Write uploaded bytes to a temp file and use fal_client.encode_file()
    to get a data URL that can be passed as image_url.

    This avoids needing a public CDN URL for local uploads.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name

    try:
        data_url = fal_client.encode_file(tmp_path)  # returns data URL
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    return data_url


# ---------- Segmentation endpoint (URL OR upload, manual box) ----------

@app.post("/segment")
async def segment(
    x_min: int = Form(...),
    y_min: int = Form(...),
    x_max: int = Form(...),
    y_max: int = Form(...),
    image_url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    """
    Accepts either:
      - image_url (form field), OR
      - file upload (form file)
    plus box coordinates.

    Returns:
      - segmented_image_url (masked/cutout with SAM2)
      - raw_image_url (raw mask visualization)
      - object_caption (short text caption of the segmented object)
    """
    # Decide which image to use:
    if file is not None:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        image_url_to_use = _image_bytes_to_data_url(
            data,
            suffix=os.path.splitext(file.filename or "upload.png")[1] or ".png",
        )
    elif image_url:
        image_url_to_use = image_url
    else:
        raise HTTPException(
            status_code=400,
            detail="Either 'image_url' form field or 'file' upload is required.",
        )

    box_prompt = {
        "x_min": x_min,
        "y_min": y_min,
        "x_max": x_max,
        "y_max": y_max,
    }

    # 1) Masked/cutout image (apply_mask = True)
    masked_response = fal_client.run(
        "fal-ai/sam2/image",
        arguments={
            "image_url": image_url_to_use,
            "box_prompts": [box_prompt],
            "apply_mask": True,
            "output_format": "png",
        },
    )

    masked_info = masked_response.get("image") or {}
    segmented_url = masked_info.get("url")

    if not segmented_url:
        return JSONResponse(
            status_code=500,
            content={
                "error": "No segmented image URL in fal response (masked)",
                "raw": masked_response,
            },
        )

    # 2) Raw mask image (apply_mask = False)
    raw_response = fal_client.run(
        "fal-ai/sam2/image",
        arguments={
            "image_url": image_url_to_use,
            "box_prompts": [box_prompt],
            "apply_mask": False,
            "output_format": "png",
        },
    )
    raw_info = raw_response.get("image") or {}
    raw_url = raw_info.get("url")

    # 3) Caption the segmented object using a vision-language model
    object_caption = None
    try:
        caption_response = fal_client.run(
            "fal-ai/moondream-next",
            arguments={
                "image_url": segmented_url,
                "prompt": "In a short noun phrase, what is the main object in this image?",
            },
        )
        # Schema is usually { "output": "..."} for captioning-like endpoints
        object_caption = caption_response.get("output")
    except Exception:
        object_caption = None

    return {
        "segmented_image_url": segmented_url,
        "raw_image_url": raw_url,
        "object_caption": object_caption,
        "input_image_url": image_url_to_use,
        "width": masked_info.get("width"),
        "height": masked_info.get("height"),
    }


# ---------- Auto-layer endpoint (Florence-2 detection + SAM2 refinement) ----------

@app.post("/auto-layers")
async def auto_layers(
    image_url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    max_candidates: int = 8,
):
    """
    Automatically propose object layers:

      1. Run Florence-2 object detection on the image to get bounding boxes.
      2. For the top N detections, run SAM2 (box prompt) to get cutouts.
      3. Return candidate layers with labels, confidences, bboxes, and cutout URLs.

    This is your "smart layering" prototype.
    """
    # Decide which image to use:
    if file is not None:
        data = await file.read()
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        image_url_to_use = _image_bytes_to_data_url(
            data,
            suffix=os.path.splitext(file.filename or "upload.png")[1] or ".png",
        )
    elif image_url:
        image_url_to_use = image_url
    else:
        raise HTTPException(
            status_code=400,
            detail="Either 'image_url' form field or 'file' upload is required.",
        )

    # 1) Run Florence-2 object detection on the image
    # Output schema for bounding boxes: "results": {"bboxes": [ {x, y, w, h, label, ...}, ... ]} 
    florence_response: Dict[str, Any] = fal_client.run(
        "fal-ai/florence-2-large/object-detection",
        arguments={"image_url": image_url_to_use},
    )

    results = florence_response.get("results") or {}
    bboxes: List[Dict[str, Any]] = results.get("bboxes") or []

    if not bboxes:
        return {"candidates": [], "image_url": image_url_to_use}

    # Sort by confidence / score if available, descending
    def _score(b):
        return float(b.get("score") or b.get("confidence") or 1.0)

    bboxes_sorted = sorted(bboxes, key=_score, reverse=True)
    bboxes_sorted = bboxes_sorted[: max_candidates]

    candidates = []

    for idx, box in enumerate(bboxes_sorted):
        # Florence bbox fields: x, y, w, h, label 
        x = float(box.get("x", 0.0))
        y = float(box.get("y", 0.0))
        w = float(box.get("w", 0.0))
        h = float(box.get("h", 0.0))

        x_min = int(x)
        y_min = int(y)
        x_max = int(x + w)
        y_max = int(y + h)

        label = box.get("label") or "object"
        conf = _score(box)

        box_prompt = {
            "x_min": x_min,
            "y_min": y_min,
            "x_max": x_max,
            "y_max": y_max,
        }

        # 2) Refine with SAM2 to get a nice cutout
        try:
            sam_response = fal_client.run(
                "fal-ai/sam2/image",
                arguments={
                    "image_url": image_url_to_use,
                    "box_prompts": [box_prompt],
                    "apply_mask": True,
                    "output_format": "png",
                },
            )
            sam_info = sam_response.get("image") or {}
            cutout_url = sam_info.get("url")
        except Exception:
            cutout_url = None

        if not cutout_url:
            # Skip if segmentation failed
            continue

        candidates.append(
            {
                "id": uuid4().hex,
                "label": label,
                "confidence": conf,
                "bbox": {
                    "x_min": x_min,
                    "y_min": y_min,
                    "x_max": x_max,
                    "y_max": y_max,
                },
                "cutout_url": cutout_url,
            }
        )

    return {
        "candidates": candidates,
        "image_url": image_url_to_use,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)
