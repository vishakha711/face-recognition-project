import cv2
import insightface
import numpy as np
import os
from tqdm import tqdm

DATASET_DIR = "dataset"
TEST_IMG = "test/WhatsApp Image 2026-02-08 at 1.41.27 AM.jpeg"
TARGET_NAMES = ["yashasvi", "sanyam", "nikhil"]

# Use larger det_size for analyzing the group photo
print("Loading model...")
app = insightface.app.FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

def normalize(v):
    norm = np.linalg.norm(v)
    if norm == 0: return v
    return v / norm

def get_faces(img, det_size):
    # RGB conversion for InsightFace
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    app.prepare(ctx_id=0, det_size=det_size)
    return app.get(rgb_img)

print("Building database (normalized RGB)...")
db = {}
if not os.path.exists(DATASET_DIR):
    print(f"Error: {DATASET_DIR} does not exist.")
else:
    for person in os.listdir(DATASET_DIR):
        person_path = os.path.join(DATASET_DIR, person)
        if not os.path.isdir(person_path): continue
        embs = []
        files = [f for f in os.listdir(person_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:50]
        
        for img_name in files:
            img = cv2.imread(img_path := os.path.join(person_path, img_name))
            if img is None: continue
            
            # Multi-scale detection
            found = False
            for dsize in [320, 640]:
                faces = get_faces(img, (dsize, dsize))
                if faces:
                    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                    embs.append(normalize(face.embedding))
                    found = True
                    break
            
            if not found:
                # Heavy padding
                h, w = img.shape[:2]
                padded = cv2.copyMakeBorder(img, h, h, w, w, cv2.BORDER_CONSTANT, value=[0,0,0])
                faces = get_faces(padded, (640, 640))
                if faces:
                    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                    embs.append(normalize(face.embedding))

        if embs:
            mean_emb = np.mean(embs, axis=0)
            db[person] = normalize(mean_emb)
            print(f"  - {person}: Built with {len(embs)} embeddings.")

print(f"Database built with {len(db)} people.")

if len(db) == 0:
    print("Error: Database is empty.")
else:
    print("Analyzing group photo...")
    test_img = cv2.imread(TEST_IMG)
    if test_img is None:
        print(f"Error: Could not load {TEST_IMG}")
    else:
        faces = get_faces(test_img, (1280, 1280))
        print(f"Total faces found in test image: {len(faces)}")
        
        for i, face in enumerate(faces):
            emb = normalize(face.embedding)
            dists = []
            for name, db_emb in db.items():
                dist = np.linalg.norm(emb - db_emb)
                dists.append((name, dist))
            
            if not dists: continue
            dists.sort(key=lambda x: x[1])
            
            best_match = dists[0][0]
            best_dist = dists[0][1]
            top_3_names = [d[0] for d in dists[:3]]
            found_target = any(name in top_3_names for name in TARGET_NAMES)
            
            if found_target or i < 10: 
                print(f"\nFace {i} (bbox: {face.bbox.astype(int)}):")
                print(f"  Best Match: {best_match} ({best_dist:.3f})")
                for name in TARGET_NAMES:
                    if name in db:
                        try:
                            rank = [d[0] for d in dists].index(name)
                            d = next(x[1] for x in dists if x[0] == name)
                            print(f"  - {name}: Rank {rank+1}, Dist {d:.3f}")
                        except ValueError: pass
                    else:
                        print(f"  - {name}: NOT IN DATABASE")