from typing import Optional, List, Dict, Any
import os
import tempfile
import json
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
    #manualResultContainer {
      margin-top: 20px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 16px;
    }
    #manualResultContainer img {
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
    #toolControls {
      display: flex;
      align-items: center;
      gap: 8px;
      margin-top: 6px;
      flex-wrap: wrap;
    }
    .tool-btn {
      border: 1px solid #ccc;
      padding: 4px 10px;
      border-radius: 4px;
      background: #f5f5f5;
      font-size: 13px;
    }
    .tool-btn.active {
      background: #2563eb;
      color: white;
      border-color: #2563eb;
    }
    button {
      cursor: pointer;
    }
    #helpBox, #helpPoints, #helpAuto {
      font-size: 13px;
      color: #444;
      margin-top: 4px;
    }
    #pointInfo {
      font-size: 12px;
      color: #444;
      margin-left: 8px;
    }
    #autoLayersContainer {
      margin-top: 20px;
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
    #autoTagsPanel {
      margin-top: 6px;
      font-size: 13px;
    }
    #tagInput {
      font-size: 12px;
      padding: 2px 4px;
      width: 200px;
    }
    #tagList {
      margin-top: 6px;
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
    }
    .tag-pill {
      display: inline-flex;
      align-items: center;
      gap: 4px;
      padding: 2px 6px;
      border-radius: 999px;
      background: #e5e7eb;
      font-size: 12px;
    }
    .tag-pill button {
      border: none;
      background: transparent;
      cursor: pointer;
      padding: 0;
      font-size: 12px;
      line-height: 1;
    }
  </style>
</head>
<body>
  <h1>SAM2 Smart Layering Demo</h1>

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

    <div id="toolControls">
      <strong>Tool:</strong>
      <button type="button" class="tool-btn active" data-tool="box">Box</button>
      <button type="button" class="tool-btn" data-tool="points">Multi-point</button>
      <button type="button" class="tool-btn" data-tool="auto">Auto</button>
      <button id="runPointsBtn" style="display:none;">Run point segmentation</button>
      <span id="pointInfo"></span>
    </div>

    <div id="helpBox">
      <strong>Box mode:</strong> drag a rectangle on the image to segment that region.
    </div>
    <div id="helpPoints" style="display:none;">
      <strong>Multi-point mode:</strong> click to add <span style="color:green">foreground</span> points;
      Ctrl/Alt/Cmd-click to add <span style="color:red">background</span> points, then hit "Run point segmentation".
    </div>
    <div id="helpAuto" style="display:none;">
      <strong>Auto mode:</strong> add tags like "dogs", "face", "person" to detect specific things, then click "Auto-detect layers".
      If you leave tags empty, it will propose all detected objects.
    </div>

    <div>
      <span id="status"></span>
    </div>
  </div>

  <canvas id="imageCanvas"></canvas>

  <div id="manualResultContainer">
    <div>
      <h2>Masked / Cutout (manual)</h2>
      <img id="maskedImage" alt="Masked segmentation will appear here" />
    </div>
    <div>
      <h2>Raw Mask (manual)</h2>
      <img id="rawImage" alt="Raw mask segmentation will appear here" />
    </div>
  </div>

  <div id="objectLabel"></div>

  <div id="autoLayersContainer" style="display:none;">
    <div id="autoTagsPanel">
      <div>
        <input
          type="text"
          id="tagInput"
          placeholder="Add tag (e.g. dogs, face, person)"
        />
        <button id="addTagBtn">Add tag</button>
        <span style="font-size:11px; color:#555;">(up to 10 tags)</span>
      </div>
      <div id="tagList"></div>
    </div>

    <div style="margin-top:8px;">
      <button id="autoLayersBtn">Auto-detect layers</button>
    </div>

    <h2 style="margin-top:12px;">Auto Layer Candidates</h2>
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

    const manualResultContainer = document.getElementById("manualResultContainer");
    const helpBox = document.getElementById("helpBox");
    const helpPoints = document.getElementById("helpPoints");
    const helpAuto = document.getElementById("helpAuto");

    const runPointsBtn = document.getElementById("runPointsBtn");
    const pointInfo = document.getElementById("pointInfo");

    const autoLayersContainer = document.getElementById("autoLayersContainer");
    const autoLayersBtn = document.getElementById("autoLayersBtn");
    const autoLayersList = document.getElementById("autoLayersList");

    const tagInput = document.getElementById("tagInput");
    const addTagBtn = document.getElementById("addTagBtn");
    const tagList = document.getElementById("tagList");

    let img = null;
    let uploadedFile = null; // chosen file
    let isDrawing = false;
    let startX = 0;
    let startY = 0;
    let currentTool = "box"; // "box" | "points" | "auto"

    // Point prompts for SAM2: [{x, y, label}] (label: 1=FG, 0=BG)
    let pointPrompts = [];
    let tags = [];

    function clearStatus() {
      statusEl.textContent = "";
    }

    function setStatus(text) {
      statusEl.textContent = text;
    }

    function updatePointInfo() {
      const fg = pointPrompts.filter(p => p.label === 1).length;
      const bg = pointPrompts.filter(p => p.label === 0).length;
      if (currentTool === "points") {
        pointInfo.textContent = `Points – FG: ${fg}, BG: ${bg}`;
      } else {
        pointInfo.textContent = "";
      }
    }

    function drawBaseImage() {
      if (!img) return;
      canvas.width = img.width;
      canvas.height = img.height;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0);
    }

    function drawBaseImageAndPoints() {
      drawBaseImage();
      if (!img) return;
      if (currentTool === "points") {
        pointPrompts.forEach(p => {
          ctx.beginPath();
          ctx.arc(p.x, p.y, 4, 0, 2 * Math.PI);
          ctx.fillStyle = p.label === 1 ? "lime" : "red";
          ctx.fill();
          ctx.strokeStyle = "black";
          ctx.lineWidth = 1;
          ctx.stroke();
        });
      }
    }

    function getCanvasCoords(e) {
      const rect = canvas.getBoundingClientRect();
      const scaleX = canvas.width / rect.width;
      const scaleY = canvas.height / rect.height;
      const x = (e.clientX - rect.left) * scaleX;
      const y = (e.clientY - rect.top) * scaleY;
      return { x, y };
    }

    function updateToolUI() {
      const buttons = document.querySelectorAll(".tool-btn");
      buttons.forEach(btn => {
        const t = btn.getAttribute("data-tool");
        btn.classList.toggle("active", t === currentTool);
      });

      // Show/hide manual vs auto areas
      if (currentTool === "auto") {
        manualResultContainer.style.display = "none";
        autoLayersContainer.style.display = "block";
      } else {
        manualResultContainer.style.display = "grid";
        autoLayersContainer.style.display = "none";
      }

      helpBox.style.display = currentTool === "box" ? "block" : "none";
      helpPoints.style.display = currentTool === "points" ? "block" : "none";
      helpAuto.style.display = currentTool === "auto" ? "block" : "none";

      runPointsBtn.style.display = currentTool === "points" ? "inline-block" : "none";

      updatePointInfo();
      drawBaseImageAndPoints();
    }

    // Tool switching
    document.querySelectorAll(".tool-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        const t = btn.getAttribute("data-tool");
        if (t && t !== currentTool) {
          currentTool = t;
          updateToolUI();
        }
      });
    });

    // Load image from URL into canvas
    loadImageBtn.addEventListener("click", () => {
      clearStatus();
      const url = imageUrlInput.value.trim();
      if (!url) {
        alert("Please enter an image URL.");
        return;
      }
      uploadedFile = null;
      fileInput.value = "";

      img = new Image();
      img.crossOrigin = "anonymous";
      img.onload = () => {
        pointPrompts = [];
        updatePointInfo();
        drawBaseImageAndPoints();
        setStatus("Image loaded from URL.");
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

      uploadedFile = file;
      imageUrlInput.value = "";

      const fileUrl = URL.createObjectURL(file);
      img = new Image();
      img.onload = () => {
        pointPrompts = [];
        updatePointInfo();
        drawBaseImageAndPoints();
        setStatus("Image loaded from file.");
        URL.revokeObjectURL(fileUrl);
      };
      img.onerror = () => {
        alert("Failed to load local image.");
        URL.revokeObjectURL(fileUrl);
      };
      img.src = fileUrl;
    });

    // Canvas mouse events
    canvas.addEventListener("mousedown", (e) => {
      if (!img) return;

      if (currentTool === "box") {
        const { x, y } = getCanvasCoords(e);
        startX = x;
        startY = y;
        isDrawing = true;
      } else if (currentTool === "points") {
        const { x, y } = getCanvasCoords(e);
        const label = (e.altKey || e.metaKey || e.ctrlKey) ? 0 : 1;
        pointPrompts.push({ x: Math.round(x), y: Math.round(y), label });
        updatePointInfo();
        drawBaseImageAndPoints();
      }
    });

    canvas.addEventListener("mousemove", (e) => {
      if (!img) return;
      if (currentTool === "box" && isDrawing) {
        const { x: currentX, y: currentY } = getCanvasCoords(e);

        drawBaseImageAndPoints();

        const w = currentX - startX;
        const h = currentY - startY;

        ctx.strokeStyle = "red";
        ctx.lineWidth = 2;
        ctx.strokeRect(startX, startY, w, h);
      }
    });

    canvas.addEventListener("mouseup", (e) => {
      if (!img) return;
      if (currentTool === "box" && isDrawing) {
        isDrawing = false;

        const { x: endX, y: endY } = getCanvasCoords(e);

        const x_min = Math.round(Math.min(startX, endX));
        const x_max = Math.round(Math.max(startX, endX));
        const y_min = Math.round(Math.min(startY, endY));
        const y_max = Math.round(Math.max(startY, endY));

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
      }
    });

    // Run point segmentation
    runPointsBtn.addEventListener("click", () => {
      if (currentTool !== "points") return;
      if (!img) {
        alert("Load an image first.");
        return;
      }
      if (!pointPrompts.length) {
        alert("Add at least one point first.");
        return;
      }

      const fd = new FormData();
      fd.append("points", JSON.stringify(pointPrompts));

      const url = imageUrlInput.value.trim();
      if (uploadedFile) {
        fd.append("file", uploadedFile);
      } else if (url) {
        fd.append("image_url", url);
      } else {
        alert("No image selected. Load from URL or choose a file first.");
        return;
      }

      setStatus("Calling /segment-points with prompts...");
      objectLabelEl.textContent = "";

      fetch("/segment-points", {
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
          setStatus("Point-based segmentation complete.");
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
          alert("Error calling /segment-points. Check console.");
        });
    });

    // Tag management for auto mode
    function renderTags() {
      tagList.innerHTML = "";
      tags.forEach((tag, idx) => {
        const pill = document.createElement("span");
        pill.className = "tag-pill";
        pill.textContent = tag;

        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = "×";
        btn.addEventListener("click", () => {
          tags.splice(idx, 1);
          renderTags();
        });

        pill.appendChild(btn);
        tagList.appendChild(pill);
      });
    }

    addTagBtn.addEventListener("click", () => {
      const raw = tagInput.value.trim();
      if (!raw) return;
      if (tags.length >= 10) {
        alert("Max 10 tags");
        return;
      }
      if (!tags.includes(raw)) {
        tags.push(raw);
        renderTags();
      }
      tagInput.value = "";
    });

    tagInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        addTagBtn.click();
      }
    });

    // Auto-detect layers (with tags)
    autoLayersBtn.addEventListener("click", () => {
      if (!img) {
        alert("Load an image first.");
        return;
      }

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

      if (tags.length > 0) {
        fd.append("tags", JSON.stringify(tags));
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

    // Init
    updateToolUI();
  </script>
</body>
</html>
    """


# ---------- Helper: turn uploaded bytes into a data URL for fal ----------

def _image_bytes_to_data_url(data: bytes, suffix: str = ".png") -> str:
    """
    Write uploaded bytes to a temp file and use fal_client.encode_file()
    to get a data URL that can be passed as image_url.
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


# ---------- Manual box segmentation ----------

@app.post("/segment")
async def segment(
    x_min: int = Form(...),
    y_min: int = Form(...),
    x_max: int = Form(...),
    y_max: int = Form(...),
    image_url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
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

    object_caption = None
    try:
        caption_response = fal_client.run(
            "fal-ai/moondream-next",
            arguments={
                "image_url": segmented_url,
                "prompt": "In a short noun phrase, what is the main object in this image?",
            },
        )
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


# ---------- Point-based segmentation (multi-point click) ----------

@app.post("/segment-points")
async def segment_points(
    points: str = Form(...),
    image_url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    """
    Segment using multiple point prompts:
      - `points` is a JSON array of {x, y, label} from the UI.
      - label: 1 = foreground, 0 = background.
    """
    try:
        raw_points = json.loads(points)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON in 'points'")

    if not isinstance(raw_points, list) or not raw_points:
        raise HTTPException(status_code=400, detail="'points' must be a non-empty JSON array")

    prompts = []
    for p in raw_points:
        try:
            x = int(p["x"])
            y = int(p["y"])
            label = int(p.get("label", 1))
        except Exception:
            raise HTTPException(status_code=400, detail="Each point must have numeric x, y, label")
        prompts.append(
            {
                "x": x,
                "y": y,
                "label": 1 if label == 1 else 0,
                "frame_index": 0,
            }
        )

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

    masked_response = fal_client.run(
        "fal-ai/sam2/image",
        arguments={
            "image_url": image_url_to_use,
            "prompts": prompts,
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
                "error": "No segmented image URL in fal response (masked, points)",
                "raw": masked_response,
            },
        )

    raw_response = fal_client.run(
        "fal-ai/sam2/image",
        arguments={
            "image_url": image_url_to_use,
            "prompts": prompts,
            "apply_mask": False,
            "output_format": "png",
        },
    )
    raw_info = raw_response.get("image") or {}
    raw_url = raw_info.get("url")

    object_caption = None
    try:
        caption_response = fal_client.run(
            "fal-ai/moondream-next",
            arguments={
                "image_url": segmented_url,
                "prompt": "In a short noun phrase, what is the main object in this image?",
            },
        )
        object_caption = caption_response.get("output")
    except Exception:
        object_caption = None

    return {
        "segmented_image_url": segmented_url,
        "raw_image_url": raw_url,
        "object_caption": object_caption,
        "input_image_url": image_url_to_use,
        "prompts_used": prompts,
        "width": masked_info.get("width"),
        "height": masked_info.get("height"),
    }


# ---------- Auto-layer endpoint (Florence-2 detection + SAM2 refinement + tags) ----------

def _expand_tag_strings(tag_strings: List[str]) -> List[str]:
    """
    Take raw tag strings like "dogs", "face", "people" and produce
    a list of lowercase substrings to match against detector labels.

    Includes some simple singular/plural handling and synonyms.
    """
    synonyms = {
        "people": ["person"],
        "person": ["person"],
        "human": ["person"],
        "humans": ["person"],
        "man": ["person"],
        "men": ["person"],
        "woman": ["person"],
        "women": ["person"],
        "face": ["person", "face"],
        "faces": ["person", "face"],
        "dog": ["dog"],
        "dogs": ["dog"],
        "cat": ["cat"],
        "cats": ["cat"],
        "car": ["car"],
        "cars": ["car"],
    }

    out: List[str] = []
    for raw in tag_strings:
        t = str(raw).lower().strip()
        if not t:
            continue
        if t in synonyms:
            out.extend(synonyms[t])
        else:
            out.append(t)
            if t.endswith("s") and len(t) > 1:
                out.append(t[:-1])
    # dedupe
    return list(dict.fromkeys(out))


@app.post("/auto-layers")
async def auto_layers(
    image_url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    max_candidates: int = 8,
    tags: Optional[str] = Form(None),
):
    """
    Automatically propose object layers:

      1. Run Florence-2 object detection on the image to get bounding boxes.
      2. Optionally filter detections by tag-based label filters (dogs, face, people, etc).
      3. For the remaining boxes, run SAM2 (box prompt) to get cutouts.
      4. Return candidate layers with labels, confidences, bboxes, and cutout URLs.

    If `tags` is omitted or empty, all detected objects are considered (as before).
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

    # Parse tags (JSON array of strings) from the form field, if provided
    tag_strings: List[str] = []
    if tags:
        try:
            parsed = json.loads(tags)
            if isinstance(parsed, list):
                tag_strings = [str(t) for t in parsed if str(t).strip()]
        except Exception:
            # If tags are malformed, just ignore and treat as no tags
            tag_strings = []

    expanded_tags = _expand_tag_strings(tag_strings)
    tag_filter_active = len(expanded_tags) > 0

    florence_response: Dict[str, Any] = fal_client.run(
        "fal-ai/florence-2-large/object-detection",
        arguments={"image_url": image_url_to_use},
    )

    results = florence_response.get("results") or {}
    bboxes: List[Dict[str, Any]] = results.get("bboxes") or []

    if not bboxes:
        return {"candidates": [], "image_url": image_url_to_use}

    def _score(b):
        return float(b.get("score") or b.get("confidence") or 1.0)

    # Optional label-based filtering using tags
    if tag_filter_active:
        filtered = []
        for b in bboxes:
            label = str(b.get("label", "")).lower()
            if any(sub in label for sub in expanded_tags):
                filtered.append(b)
        bboxes = filtered

    if not bboxes:
        # No detections matched the tags
        return {"candidates": [], "image_url": image_url_to_use}

    bboxes_sorted = sorted(bboxes, key=_score, reverse=True)[:max_candidates]

    candidates = []

    for box in bboxes_sorted:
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
        "applied_tags": tag_strings,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)