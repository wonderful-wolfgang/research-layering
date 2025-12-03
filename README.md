# Smart Layering Demo (FastAPI + fal.ai + SAM2 + Florence-2)

This repo is a small prototype for **“smart layering”** on images:

- Manual mode: draw a box on an image → segment that region with **SAM2**.
- Smart mode: automatically detect objects → refine each with **SAM2** → return cutout “layer candidates”.

Everything runs through a **FastAPI** backend using **fal.ai** models.

---

## Features

- Load image from **URL** or **local file upload**
- Manual segmentation:
  - Drag a box on the image
  - Backend calls `fal-ai/sam2/image`
  - Returns:
    - Masked / cutout image
    - Raw mask image
    - Short caption describing the object (via `fal-ai/moondream-next`)
- Smart auto-layers:
  - Backend calls `fal-ai/florence-2-large/object-detection` for bounding boxes
  - Refines each box with `fal-ai/sam2/image` to get a clean cutout
  - Returns a list of **layer candidates**: thumbnails, labels, confidences, bounding boxes

---

## Requirements

- Python 3.9+
- A [fal.ai](https://fal.ai/) account and API key

Python packages:

```bash
pip install fastapi uvicorn fal-client python-dotenv
```

---

## Setup

1. Clone the repo and `cd` into it.
2. Create a `.env` file:

   ```env
   FAL_KEY=your-fal-api-key-here
   ```

3. Make sure `main.py` is in the root directory (the one shown in this README).

---

## Running the app

Run with uvicorn (recommended):

```bash
uvicorn main:app --reload --port 8001
```

Or via the `if __name__ == "__main__"` block:

```bash
python main.py
```

Then open:

```text
http://localhost:8001/
```

---

## Using the UI

1. **Choose an image**
   - Paste an **Image URL** and click **“Load from URL”**, or
   - Use **“choose an image file”** to upload from your machine.

2. **Manual segmentation (box mode)**
   - Drag a rectangle over the image on the canvas.
   - The app calls `POST /segment`:
     - Uses SAM2 with a box prompt.
     - Returns a cutout, raw mask, and a short object caption.
   - The results appear below the canvas.

3. **Smart auto-layers**
   - Click **“Auto-detect layers”**.
   - The app calls `POST /auto-layers`:
     - Runs Florence-2 object detection on the image.
     - For the top detections, runs SAM2 to get cutouts.
   - A grid of **auto-layer candidates** is shown:
     - Thumbnail of each cutout
     - Label (e.g. `car`, `person`)
     - Confidence and bounding box

This is where you’d plug into your own system to turn chosen candidates into real layers in your editor.

---

## API Overview

### `GET /`

- Returns the simple HTML UI:
  - Image URL input + file upload
  - Canvas for box drawing
  - Buttons for manual segmentation and auto-layering
  - Results panels and candidate list

### `POST /segment`

**Form fields:**

- `x_min`, `y_min`, `x_max`, `y_max` (int) – box coordinates in image pixel space  
- `image_url` (optional, string) – remote image URL  
- `file` (optional, file) – uploaded image

**Returns:**

- `segmented_image_url` – SAM2-masked cutout image
- `raw_image_url` – raw mask visualization from SAM2
- `object_caption` – short description of the segmented object
- `width`, `height` – size of the segmented image

### `POST /auto-layers`

**Form fields:**

- `image_url` (optional, string) – remote image URL  
- `file` (optional, file) – uploaded image  
- `max_candidates` (optional, int, default 8)

**Returns:**

- `candidates`: array of
  - `id` – candidate ID
  - `label` – detector label (e.g. `person`, `car`)
  - `confidence` – detection score
  - `bbox` – `{ x_min, y_min, x_max, y_max }`
  - `cutout_url` – SAM2-refined cutout image
- `image_url` – the image URL used (data URL for uploads)

---

## Next Steps / Ideas

- Promote selected candidates into real layers in your own project system.
- Add multi-point prompts or brush-based refinement for masks.
- Attach metadata (labels, confidences, masks) to your own asset / layer models.

This repo is meant as a reference / starting point — feel free to fork and adapt.
