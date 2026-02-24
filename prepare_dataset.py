import os
import requests
import zipfile
import json
import math
from pycocotools.coco import COCO

DATA_DIR = "./coco_data"
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
VAL_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
TRAIN_ANN_FILE = os.path.join(DATA_DIR, "annotations", "instances_train2017.json")
VAL_ANN_FILE = os.path.join(DATA_DIR, "annotations", "instances_val2017.json")

def download_file(url, save_path):
    if os.path.exists(save_path):
        print(f"{save_path} already exists. Skipping download.")
        return
    
    print(f"Downloading {url} to {save_path}...")
    try:
        response = requests.get(url, stream=True)
        with open(save_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print("Download complete.")
    except Exception as e:
        print(f"Error downloading {url}: {e}")

def unzip_file(zip_path, extract_to):
    print(f"Unzipping {zip_path} to {extract_to}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print("Unzip complete.")
    except Exception as e:
        print(f"Error unzipping {zip_path}: {e}")

def get_unseen_classes(coco):
    """
    Identify unseen classes based on 65/15 split rule:
    Pick 20% most rare classes from each supercategory based on instance counts.
    """
    cats = coco.loadCats(coco.getCatIds())
    cat_ids = coco.getCatIds()
    
    # Count instances per category
    cat_counts = {}
    for cat_id in cat_ids:
        ann_ids = coco.getAnnIds(catIds=[cat_id])
        cat_counts[cat_id] = len(ann_ids)
    
    # Group by supercategory
    supercats = {}
    for cat in cats:
        supercat = cat['supercategory']
        if supercat not in supercats:
            supercats[supercat] = []
        supercats[supercat].append({'id': cat['id'], 'name': cat['name'], 'count': cat_counts[cat['id']]})
        
    unseen_classes = []
    print("\nDetermining Unseen Classes (20% rare per supercategory):")
    for sc, items in supercats.items():
        # Sort by count (ascending)
        items.sort(key=lambda x: x['count'])
        
        # Use round() to get 15 classes (standard 65/15 split logic matches this)
        n_unseen = int(round(len(items) * 0.2))
        
        unseen_for_sc = items[:n_unseen]
        unseen_names = [item['name'] for item in unseen_for_sc]
        unseen_classes.extend(unseen_names)
        
        print(f"Supercategory: {sc} (Total: {len(items)})")
        print(f"  Unseen ({n_unseen}): {unseen_names}")
        print(f"  All counts: {[(item['name'], item['count']) for item in items]}")

    print(f"\nTotal Unseen Classes: {len(unseen_classes)}")
    return unseen_classes

def prepare_coco_data():
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR)

    # Download Annotations
    ann_zip_path = os.path.join(DATA_DIR, "annotations_trainval2017.zip")
    if not os.path.exists(ann_zip_path):
         download_file(ANNOTATIONS_URL, ann_zip_path)
    
    ann_dir = os.path.join(DATA_DIR, "annotations")
    if not os.path.exists(ann_dir):
        unzip_file(ann_zip_path, DATA_DIR)

    # Download Val Images
    val_zip_path = os.path.join(DATA_DIR, "val2017.zip")
    if not os.path.exists(val_zip_path):
        download_file(VAL_IMAGES_URL, val_zip_path)
    
    val_dir = os.path.join(DATA_DIR, "val2017")
    if not os.path.exists(val_dir):
        unzip_file(val_zip_path, DATA_DIR)

    print("COCO data prepared.")

    # Load Train Annotations to determine split
    print(f"Loading {TRAIN_ANN_FILE} to determine split...")
    coco = COCO(TRAIN_ANN_FILE)
    unseen_classes = get_unseen_classes(coco)
    
    # Save unseen classes list
    with open("unseen_classes.txt", "w") as f:
        for name in unseen_classes:
            f.write(name + "\n")
    print("Unseen classes saved to unseen_classes.txt")

if __name__ == "__main__":
    prepare_coco_data()
