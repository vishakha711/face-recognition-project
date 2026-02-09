# Face Recognition System Documentation

This document provides a technical overview of the project structure, the processing pipeline, and the models used for face recognition.

## 1. Project Structure

```text
FACE RECOGNITION/
├── videos/             # Input training videos (one per person)
├── dataset/            # Extracted face crops for the training database
├── test/               # Test images (group photos to recognize)
├── output/             # Final results with bounding boxes and labels
├── scrapping.py        # STEP 1: Extracts face crops from videos
├── pipeline.py         # STEP 2: Optimized Recognition (Caching + Single-test)
├── target_diagnostics.py# Debugging: Analyzes distances for specific individuals
├── face_db.npy         # Serialized database (Automatically loaded to save time)
└── .venv/              # Python virtual environment
```

## 2. Processing Pipeline

The system operates in two main phases: **Data Scraping** and **Recognition**.

### Phase 1: Scraping (`scrapping.py`)
1. **Video Decoding**: Iterates through frames in `videos/`.
2. **Detection**: Uses `InsightFace` (RGB mode) to locate faces.
3. **Quality Filtering**:
   - **Sharpness**: A Laplacian variance filter skips blurry frames.
   - **Uniqueness**: A perceptual hashing mechanism skips near-identical frames.
4. **Padding**: Adds **50% padding** around the face to ensure the model captures the full head shape and hair context.
5. **Storage**: Saves BGR crops to `dataset/`.

### Phase 2: Recognition (`pipeline.py`)
1. **Database Loading (Optimized)**:
   - Automatically checks for `face_db.npy`.
   - If found, it skips the slow "Build Database" step and loads instantly.
   - Use `--rebuild` to force a rebuild if you add new people to `dataset/`.
2. **Identification Mode**:
   - **Single Image**: Process a specific file passed as an argument.
   - **Batch**: If no argument is given, it processes everything in `test/`.
3. **Face Analysis**:
     - If `distance < 1.1`, identifies as the person.
     - Otherwise, labels as "Unknown".
3. **Visualization**: Draws green (match) or red (unknown) boxes and labels on the image.

## 3. Models Used
The system utilizes the **InsightFace (Buffalo_L)** model pack, which is state-of-the-art for open-source recognition.

| Component | Model Filename | Architecture |
| :--- | :--- | :--- |
| **Detection** | `det_10g.onnx` | RetinaFace (ResNet50) |
| **Recognition** | `w600k_r50.onnx` | ArcFace (ResNet50) |

*Note: All models are run in **RGB** color space. Using BGR (OpenCV default) will significantly degrade accuracy.*

## 4. Performance Tuning
- **Threshold**: Set to `1.1`.
- **Fast Testing**: 
  ```powershell
  python pipeline.py path/to/image.jpg
  ```
- **Force Rebuild**:
  ```powershell
  python pipeline.py --rebuild
  ```
- **High-Resolution (4K) Tuning**:
  If you are testing 4K images (like 4000x3000), use `DET_SIZE_TEST = (2500, 2500)` and `det_thresh = 0.3` in the code to ensure small faces are detected.