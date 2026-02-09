import os
import cv2
import numpy as np
from tqdm import tqdm
import insightface

VIDEO_DIR = "videos"
OUTPUT_DIR = "dataset"
FRAME_SKIP = 5
SHARPNESS_THRESHOLD = 15.0 # Loosened for better capture
MAX_IMAGES_PER_PERSON = 100 

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Initialize InsightFace
print("Loading InsightFace for scraping...")
app = insightface.app.FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

def get_sharpness(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def img_hash(img):
    img = cv2.resize(img, (32, 32))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    avg = gray.mean()
    return gray > avg

def extract_faces(video_path, save_folder):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    frame_count = 0
    img_count = 0
    hashes = []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pbar = tqdm(total=total_frames, desc=os.path.basename(video_path))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        pbar.update(1)

        if frame_count % FRAME_SKIP != 0:
            continue
        
        if img_count >= MAX_IMAGES_PER_PERSON:
            break

        # InsightFace expects RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = app.get(rgb_frame)

        for face in faces:
            bbox = face.bbox.astype(int)
            x1, y1, x2, y2 = bbox
            
            # Add 50% padding for better recognition context
            w, h = x2 - x1, y2 - y1
            pw, ph = int(w * 0.5), int(h * 0.5)
            
            x1 = max(0, x1 - pw)
            y1 = max(0, y1 - ph)
            x2 = min(frame.shape[1], x2 + pw)
            y2 = min(frame.shape[0], y2 + ph)

            crop = frame[y1:y2, x1:x2] # Save BGR for visual consistency if needed, but recognition uses RGB

            if crop.size == 0:
                continue
                
            # Sharpness check
            if get_sharpness(crop) < SHARPNESS_THRESHOLD:
                continue

            # Duplicate check
            hsh = img_hash(crop)
            is_duplicate = False
            for old_hsh in hashes:
                if np.count_nonzero(hsh != old_hsh) < 3: # Loosened hash threshold
                    is_duplicate = True
                    break
            
            if is_duplicate:
                continue

            hashes.append(hsh)
            img_count += 1
            filename = os.path.join(
                save_folder,
                f"img_{img_count:04d}.jpg"
            )
            cv2.imwrite(filename, crop)
            
            if img_count >= MAX_IMAGES_PER_PERSON:
                break

    cap.release()
    pbar.close()
    print(f"Extracted {img_count} faces from {os.path.basename(video_path)}")

if __name__ == "__main__":
    for video in os.listdir(VIDEO_DIR):
        if not video.lower().endswith((".mp4", ".avi", ".mov")):
            continue

        name = os.path.splitext(video)[0]
        save_path = os.path.join(OUTPUT_DIR, name)
        os.makedirs(save_path, exist_ok=True)

        extract_faces(os.path.join(VIDEO_DIR, video), save_path)

    print("\nAll videos processed.")