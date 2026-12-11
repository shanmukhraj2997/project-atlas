# Level 3 — Live Prompt-Driven Object Segmentation & Localization

A real-time, CPU-friendly computer vision pipeline that locates, segments, and tracks an arbitrary object described in plain English across **both complete video files and live frame streams** using a single unified `process_frame(frame, timestamp, description) -> result` API.

---

## Architecture Overview

1. **Asynchronous Semantic Grounding (`grounder.py`)**:
   - `VisionGrounder` converts a plain-English prompt (e.g., *"Find the red coffee mug near the left edge"*) into a structured JSON target proposal (`bbox`, optional positive/negative points, confidence, attributes).
   - Supports **Real API mode** (OpenAI-compatible `/chat/completions` or Gemini `:generateContent` REST API via `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`) and **Offline/Mock mode** (zero paid keys required).
   - `AsyncGrounderWorker` runs grounding on a background daemon thread with a latest-frame-wins slot so the per-frame tracking loop **never blocks** waiting on VLM latency.
2. **High-FPS Binary Segmentation & Tracking (`segmenter_tracker.py`)**:
   - On VLM grounding updates (startup, periodic keyframes, or re-acquisition), `SegmenterTracker` runs OpenCV **GrabCut** on a bounded-resolution padded ROI to extract a genuine pixel-level binary mask and learns a foreground HSV histogram + Lab foreground/background color model + `goodFeaturesToTrack` keypoints.
   - Between VLM updates, it propagates the target using target-only **sparse Lucas-Kanade optical flow** plus a RANSAC-validated **partial affine motion model** (translation, rotation, gentle scale), **local HSV backprojection + Lab contrast segmentation**, **morphological opening/closing**, and **connected-component selection**. The affine-warped prior keeps mask capture stable during handheld rotation without turning a lost object into a stale mask.
   - Temporal area/jump gates reject implausible teleports and detect occlusion/absence (`TRACKING` → `REACQUIRING` → `LOST` with `area_px = 0`, never hallucinating fake masks).
3. **Unified Runner & Overlay (`runner.py`, `frame_sources.py`)**:
   - `VisionPipeline.process_frame(frame, timestamp, description)` is called identically for `--video`, `--live <camera_idx>`, `--live <frame_dir>`, and programmatic iterables.
   - Outputs per-frame records to `candidate/vision/out/tracks.jsonl` and visual overlay to `candidate/vision/out/annotated.mp4`.

---

## Folder Structure

```text
candidate/vision/
├── __init__.py
├── grounder.py              # Async VisionGrounder (OpenAI/Gemini REST + mock mode)
├── segmenter_tracker.py     # GrabCut + LK optical flow + morphology + CC + geometry
├── frame_sources.py         # VideoFileSource, WebcamSource, FrameDirectorySource
├── runner.py                # process_frame() API, CLI, JSONL logger, visual overlay
├── synthetic_video.py       # Deterministic 640x480 test video & shape generator
├── test_and_benchmark.py    # Unit tests, synthetic end-to-end test, CPU FPS benchmark
├── requirements.txt         # numpy, opencv-python
├── .env.example             # VISION_API_URL, VISION_API_KEY, VISION_MODEL template
├── README.md                # This file
└── out/                     # Generated tracks.jsonl, annotated.mp4, synthetic_sample.mp4
```

---

## Installation

```bash
python -m pip install -r candidate/vision/requirements.txt
```

Dependencies: `numpy>=1.26.0`, `opencv-python>=4.9.0` (Python 3.10+ standard library handles HTTP/JSON/threading).

---

## Environment Variable Configuration (Evaluator Live API Setup)

Copy `.env.example` to `candidate/vision/.env` (never commit `.env` or real keys) or export in your shell:

```bash
VISION_API_URL=https://api.openai.com/v1
VISION_API_KEY=your-api-key-here
VISION_MODEL=gpt-4o-mini
```

Gemini REST endpoints (`https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent`) are also auto-detected when `VISION_API_URL` contains `generativelanguage.googleapis.com` or `:generateContent`.

---

## Execution Commands

### 1. Run Offline Tests & CPU Benchmark
```bash
python candidate/vision/test_and_benchmark.py
```

### 2. Run on a Complete Video File
```bash
python candidate/vision/runner.py --prompt "Find the red coffee mug near the left edge" --video sample.mp4
```
*(Add `--mode mock` to force offline heuristic mode without an API key, or `--show` for a live preview window.)* Mock mode supports color grounding and recognizes elongated shapes for `pen`/`pencil`/`marker`; it intentionally reports `LOST` rather than treating a broad blue object as a pen. For reliable arbitrary-object semantics, set `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` and use `--mode api` (or `--mode auto`).

### 3. Run on a Live Webcam
```bash
python candidate/vision/runner.py --prompt "Track the person carrying a backpack" --live 0 --show
```

### 4. Run on a Frame Directory Stream
```bash
python candidate/vision/runner.py --prompt "Find the silver wrench on the table" --live path/to/frames
```

---

## Output Format (`candidate/vision/out/tracks.jsonl`)

One JSON object per frame:
- `frame_idx`, `timestamp_ms`
- `status`: `"TRACKING"` | `"REACQUIRING"` | `"LOST"`
- `centroid_px` (`[cx, cy]` or `null`), `centroid_norm` (`[nx, ny]` in `[0, 1]` or `null`)
- `bbox` (`[x, y, w, h]` or `null`), `orientation_deg` (principal axis in `[0, 180)` degrees or `null`)
- `area_px`, `area_pct`, `displacement_px`, `velocity_px_s`
- `fps_instant`, `vlm_sync_age_ms`

When `status == "LOST"`, `area_px` is `0` and `centroid_px`, `bbox`, and `orientation_deg` are `null`.

---

## Known Limitations
- Offline mock mode uses a lightweight HSV color/saliency heuristic; complex semantic queries (e.g., *"the person carrying a backpack"*) require live VLM mode (`VISION_API_KEY` + `VISION_API_URL`).
- Rapid severe illumination changes between keyframes can temporarily reduce Lab/HSV segmentation confidence until the next asynchronous VLM keyframe refresh.
- Objects with 180° rotational symmetry have an inherent 180° principal-axis ambiguity, handled consistently via `[0, 180)` normalization.
