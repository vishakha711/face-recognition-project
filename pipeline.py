import os
import cv2
import numpy as np
from tqdm import tqdm
import insightface
import argparse
import sys

# ================= CONFIG =================
VIDEO_DIR = "videos"
DATASET_DIR = "dataset"
TEST_DIR = "test"
OUTPUT_DIR = "output"
DB_PATH = "face_db.npy"

MATCH_THRESHOLD = 1.1  # Threshold for RGB Euclidean distance
DET_SIZE_TRAIN = (640, 640)
DET_SIZE_TEST = (1280, 1280) # Size per tile (higher effective zoom)

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= MODEL =================
print("\n--- Loading InsightFace ---")
app = insightface.app.FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=DET_SIZE_TRAIN)

def normalize(v):
    norm = np.linalg.norm(v)
    if norm == 0: return v
    return v / norm

def get_faces(img, det_size, det_thresh=0.45):
    # Convert BGR (OpenCV) to RGB (InsightFace)
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    app.prepare(ctx_id=0, det_size=det_size, det_thresh=det_thresh)
    return app.get(rgb_img)

def nms(faces, iou_thresh=0.4):
    """Simple Non-Maximum Suppression to merge overlapping boxes from tiles."""
    if not faces: return []
    
    # Sort by detection score (faces from InsightFace have `.det_score`)
    faces = sorted(faces, key=lambda f: f.det_score, reverse=True)
    keep = []
    
    while faces:
        best_face = faces.pop(0)
        keep.append(best_face)
        
        remaining = []
        for f in faces:
            # Calculate IOU
            b1, b2 = best_face.bbox, f.bbox
            x1 = max(b1[0], b2[0])
            y1 = max(b1[1], b2[1])
            x2 = min(b1[2], b2[2])
            y2 = min(b1[3], b2[3])
            
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
            area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
            iou = inter / float(area1 + area2 - inter + 1e-6)
            
            if iou < iou_thresh:
                remaining.append(f)
        faces = remaining
    return keep

# ================= DATABASE =================
def build_database(force=False):
    if not force and os.path.exists(DB_PATH):
        print(f"\n--- Loading Database from {DB_PATH} ---")
        try:
            return np.load(DB_PATH, allow_pickle=True).item()
        except Exception as e:
            print(f"Error loading {DB_PATH}: {e}. Rebuilding...")

    print("\n--- Building Robust Database (RGB) ---")
    db = {}

    if not os.path.exists(DATASET_DIR):
        print("Error: Dataset directory not found.")
        return {}

    people = [p for p in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, p))]
    
    for person in tqdm(people, desc="People"):
        folder = os.path.join(DATASET_DIR, person)
        embeddings = []
        images = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:50]

        for img_name in images:
            img = cv2.imread(os.path.join(folder, img_name))
            if img is None: continue
            
            # Training uses standard detection
            found = False
            for dsize in [320, 640]:
                faces = get_faces(img, (dsize, dsize), det_thresh=0.5)
                if faces:
                    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                    embeddings.append(normalize(face.embedding))
                    found = True
                    break
            
            if not found:
                h, w = img.shape[:2]
                padded = cv2.copyMakeBorder(img, h, h, w, w, cv2.BORDER_CONSTANT, value=[0,0,0])
                faces = get_faces(padded, (640, 640), det_thresh=0.5)
                if faces:
                    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                    embeddings.append(normalize(face.embedding))

        if embeddings:
            mean_emb = np.mean(embeddings, axis=0)
            db[person] = normalize(mean_emb)

    np.save(DB_PATH, db)
    print(f"Database built with {len(db)} people.")
    return db

# ================= RECOGNITION =================
def process_single_image(img_path, db):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not read image {img_path}")
        return

    img_name = os.path.basename(img_path)
    h, w = img.shape[:2]
    
    # --- TILING LOGIC ---
    print(f"\n--- Tiling Detection for {img_name} ({w}x{h}) ---")
    all_faces = []
    
    # 3x3 Grid with 20% overlap
    tiles_x, tiles_y = 3, 3
    overlap = 0.2
    
    tile_w = int(w / (tiles_x - (tiles_x - 1) * overlap))
    tile_h = int(h / (tiles_y - (tiles_y - 1) * overlap))
    step_x = int(tile_w * (1 - overlap))
    step_y = int(tile_h * (1 - overlap))
    
    for ty in range(tiles_y):
        for tx in range(tiles_x):
            x1 = tx * step_x
            y1 = ty * step_y
            x2 = min(x1 + tile_w, w)
            y2 = min(y1 + tile_h, h)
            
            tile = img[y1:y2, x1:x2]
            # Use a slightly lower thresh for tiles but higher than full detection
            faces = get_faces(tile, DET_SIZE_TEST, det_thresh=0.45)
            
            for face in faces:
                # Map coordinates back to original image
                face.bbox[0] += x1
                face.bbox[1] += y1
                face.bbox[2] += x1
                face.bbox[3] += y1
                # Landmarks also need mapping
                if face.kps is not None:
                    face.kps[:, 0] += x1
                    face.kps[:, 1] += y1
                all_faces.append(face)

    # Add detection of whole image as fallback for very large faces
    full_faces = get_faces(img, DET_SIZE_TEST, det_thresh=0.45)
    all_faces.extend(full_faces)
    
    # Non-Maximum Suppression to merge duplicates
    filtered_faces = nms(all_faces)
    
    # Final Geometric Cleanup
    true_faces = []
    for f in filtered_faces:
        bbox = f.bbox.astype(int)
        fw = bbox[2] - bbox[0]
        fh = bbox[3] - bbox[1]
        if 0.6 < (fw/float(fh)) < 1.4:
            true_faces.append(f)

    print(f"Final Count: {len(true_faces)} faces (Merged {len(all_faces)} raw detections)")

    for face in true_faces:
        emb = normalize(face.embedding)
        best_match, best_dist = "Unknown", 999

        for name, db_emb in db.items():
            dist = np.linalg.norm(emb - db_emb)
            if dist < best_dist:
                best_dist, best_match = dist, name

        if best_dist > MATCH_THRESHOLD:
            label, color = "Unknown", (0, 0, 255)
        else:
            label, color = f"{best_match} ({best_dist:.2f})", (0, 255, 0)

        x1, y1, x2, y2 = face.bbox.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    out_path = os.path.join(OUTPUT_DIR, img_name)
    cv2.imwrite(out_path, img)
    print(f"Saved: {out_path}")

    out_path = os.path.join(OUTPUT_DIR, img_name)
    cv2.imwrite(out_path, img)
    print(f"Saved: {out_path}")

def recognize_images(db):
    print("\n--- Running Batch Recognition (RGB) ---")
    test_files = [f for f in os.listdir(TEST_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for img_name in test_files:
        process_single_image(os.path.join(TEST_DIR, img_name), db)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Face Recognition Pipeline")
    parser.add_argument("image", nargs="?", help="Path to a single image to test")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuild the face database")
    args = parser.parse_args()

    db = build_database(force=args.rebuild)
    
    if db:
        if args.image:
            process_single_image(args.image, db)
        else:
            recognize_images(db)
    else:
        print("No database available. Check your 'dataset' folder.")
    
    print("\nPipeline finished.")