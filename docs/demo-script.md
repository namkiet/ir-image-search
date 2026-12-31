# Video Demo Script (~2 minutes) — Final Unified CLIP Build

Synced verbatim with the current UI in `src/ir_search/app.py` (**123,287 full COCO 2017 `train+val` images**, unified **`openai/clip-vit-base-patch32`**, no example chips, **Multimodal Weights & Filters** collapsed by default, progressive direct-URL thumbnail streaming locally).

---

## Pre-Recording Warm-Up (Do BEFORE Hitting Record)

1. Start the local server (100% CPU, zero HF ZeroGPU quota):
   ```powershell
   uv run python -m ir_search.app
   ```
2. Open **`http://127.0.0.1:7860`** in your browser.
3. Run one throwaway search (`cute cat portrait`) so CLIP weights load into RAM once (warm text queries run in ~22–27 ms across all 123,287 images; sketches in ~290 ms, and thumbnails stream in progressively right after the spinner stops).
4. Click **Clear**, then click **Browse Catalog** so the initial 12 COCO 2017 thumbnails are showing.
5. Start screen recording (**Win + G** → Record, or **OBS Studio**), 1080p recommended.

---

## Shot-by-Shot Script (Exact Clicks + Narration)

### 1. Intro & Overview (`0:00 – 0:15`)
- **Screen**: Browser showing `http://127.0.0.1:7860` with the initial 12 COCO thumbnails and collapsed **Multimodal Weights & Filters** accordion.
- **Actions**: Slowly hover over the title header, then over the right-hand **Search Results** gallery.
- **Say**:
  > *"Hi, I'm Trinh Vo Nam Kiet, student ID 24125013. This is my interactive multimodal image search interface for the Information Retrieval assignment. It searches all 123,287 COCO 2017 images in a single unified CLIP ViT-B/32 embedding space using text, reference image, freehand sketch, or any weighted combination."*

### 2. Text Query & Result Inspection (`0:15 – 0:45`)
- **Actions**:
  1. Click the **Text Query** box.
  2. Type: `red sports car on road`
  3. Click **Search** (or press **Enter**).
  4. Point to the status bar (`12 results in ... ms · Modalities: text (1.0) · Score: CLIP cosine` — the spinner stops immediately while thumbnails stream in).
  5. Click the **1st thumbnail** (`0.301 · A red car driving past a red fire hydrant on a curvy street.`).
  6. Show the **Selected Result** panel (`Title`, `Category: coco`, `Cosine Similarity: 0.3006`, `Resolution: 480 × 640`, `COCO train2017` & `Direct Image` links).
- **Say**:
  > *"First, let's run a text query for 'red sports car on road'. Search finishes in about 25 milliseconds across 123,287 images and thumbnails stream in progressively. Clicking any thumbnail reveals its caption title, cosine similarity score, resolution, and direct COCO and Flickr source links."*

### 3. Second Text Query & Browsing Top-K (`0:45 – 1:05`)
- **Actions**:
  1. Click **Clear**.
  2. Type: `cute cat portrait` into **Text Query**.
  3. Click the **Multimodal Weights & Filters** accordion header to expand it.
  4. Drag **Top-K Results** from `12` to `16`.
  5. Click **Search**.
  6. Scroll through the 4×4 gallery of cat results (notice the old **Selected Result** panel reset cleanly).
- **Say**:
  > *"Let's clear, search for 'cute cat portrait', and open Multimodal Weights and Filters to increase Top-K from 12 to 16. Notice the previous selection details clear automatically when a new query runs, and thumbnails load cleanly inside the scrollable gallery."*

### 4. Freehand Sketch Query (`1:05 – 1:35`)
- **Actions**:
  1. Click **Clear**.
  2. Click the **Sketch Canvas** tab.
  3. Draw a simple **circle with two clock hands** inside the white canvas (using the default black brush).
  4. Keep **Text Query** empty, and click **Search**.
  5. Wait briefly (~200–300 ms encoding + thumbnail fetch); point to the status bar (`Modalities: sketch (0.8) · Score: CLIP cosine`).
  6. Point out the retrieved clock images right at the top of the gallery.
- **Say**:
  > *"Next, let's search using only a freehand sketch. I'll draw a simple circle with two clock hands—no text at all. Our preprocessor flattens transparency onto white and crops tightly around the strokes into a square canvas, then encodes it directly with CLIP. Even with zero text, the top results are all clocks."*

### 5. Combined Multimodal Query: Text + Sketch (`1:35 – 1:55`)
- **Actions**:
  1. Leave the clock sketch on the **Sketch Canvas**.
  2. Click **Text Query** and type: `wall clock`
  3. Expand **Multimodal Weights & Filters** (if collapsed).
  4. Drag **Text Weight** to `1.0` and **Sketch Weight** to `0.8` (or nudge to `1.2` to show interactive control).
  5. Click **Search**.
  6. Point to the status bar (`Modalities: text (1.0), sketch (0.8) · Score: CLIP cosine`) and scroll briefly over the top clock matches.
- **Say**:
  > *"Finally, we can combine modalities. Keeping the clock sketch, I add the text 'wall clock' and adjust the weights inside the collapsible panel. Both embeddings are L2-normalized and fused directly in CLIP's shared 512-dimensional vector space—bringing wall clocks straight to the top."*

### 6. Wrap-Up & Report (`1:55 – 2:10`)
- **Actions**: Briefly switch to `README.md` or `report/main.pdf` (showing the architecture diagram + SBIR benchmark table + AI disclosure).
- **Say**:
  > *"All 123,287 embeddings are stored offline on Hugging Face Hub with no raw images redistributed—keeping the submission ZIP around 1 megabyte—and the full source code, quick-start instructions, benchmark report, and AI tool disclosure are included. Thanks for watching!"*

---

## After Recording

1. Save the recording as **`demo.mp4`** in the project root (`c:\Users\ADMIN\Desktop\APCS\Term 7\IR\Assignment\demo.mp4`).
2. Add `demo.mp4` into **`24125013.zip`** (or tell me and I'll repackage it for you!).
3. Double-check `24125013.zip` contains: source code + `README.md`, `report/main.pdf`, and `demo.mp4` — then submit before **11:59 PM tonight (31 Dec 2026)**.
