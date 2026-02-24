import os
import json
import argparse
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Constants
DATA_DIR = "./coco_data"
VAL_ANN_FILE = os.path.join(DATA_DIR, "annotations", "instances_val2017.json")
UNSEEN_CLASSES_FILE = "unseen_classes.txt"
LIMIT = 500  # Must match the limit used in eval_coco.py

def get_unseen_classes():
    if not os.path.exists(UNSEEN_CLASSES_FILE):
        print(f"Error: {UNSEEN_CLASSES_FILE} not found.")
        return []
    with open(UNSEEN_CLASSES_FILE, "r") as f:
        classes = [line.strip() for line in f.readlines() if line.strip()]
    return classes

def evaluate_file(result_file, unseen_classes, cocoGt, limit):
    if not os.path.exists(result_file):
        print(f"Warning: {result_file} not found.")
        return None

    try:
        with open(result_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or len(data) == 0:
            print(f"Warning: {result_file} has no detections.")
            return None
    except Exception as e:
        print(f"Error reading results from {result_file}: {e}")
        return None

    try:
        cocoDt = cocoGt.loadRes(result_file)
    except Exception as e:
        print(f"Error loading results from {result_file}: {e}")
        return None

    cocoEval = COCOeval(cocoGt, cocoDt, 'bbox')
    
    # Restrict to unseen classes
    cat_ids = []
    for name in unseen_classes:
        ids = cocoGt.getCatIds(catNms=[name])
        if ids:
            cat_ids.extend(ids)
            
    cocoEval.params.catIds = cat_ids
    cocoEval.params.imgIds = sorted(cocoGt.getImgIds())[:limit] if limit else sorted(cocoGt.getImgIds())
    
    # Suppress output during evaluation to keep table clean
    import sys
    original_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    
    cocoEval.evaluate()
    cocoEval.accumulate()
    cocoEval.summarize()
    
    sys.stdout = original_stdout
    
    # Extract key metrics
    # stats[0] = AP @ IoU=0.50:0.95
    # stats[1] = AP @ IoU=0.50
    # stats[2] = AP @ IoU=0.75
    return {
        "AP": cocoEval.stats[0],
        "AP50": cocoEval.stats[1],
        "AP75": cocoEval.stats[2]
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=LIMIT)
    args = parser.parse_args()

    unseen_classes = get_unseen_classes()
    if not unseen_classes:
        return

    print(f"Loading Ground Truth from {VAL_ANN_FILE}...")
    cocoGt = COCO(VAL_ANN_FILE)
    
    experiments = [
        ("Baseline (Names)", "results_baseline.json"),
        ("Template", "results_template.json"),
        ("Description", "results_description.json"),
        ("Synonyms", "results_synonyms.json")
    ]
    
    results_table = []
    
    print("\nEvaluating Experiments...")
    for name, filename in experiments:
        print(f"Processing {name}...")
        metrics = evaluate_file(filename, unseen_classes, cocoGt, limit=args.limit)
        if metrics:
            results_table.append({
                "Experiment": name,
                "mAP (0.5:0.95)": metrics["AP"],
                "AP50": metrics["AP50"],
                "AP75": metrics["AP75"]
            })
    
    # Print Table
    print("\n" + "="*65)
    print(f"{'Experiment':<20} | {'mAP':<10} | {'AP50':<10} | {'AP75':<10}")
    print("-" * 65)
    for row in results_table:
        print(f"{row['Experiment']:<20} | {row['mAP (0.5:0.95)']:<10.3f} | {row['AP50']:<10.3f} | {row['AP75']:<10.3f}")
    print("="*65 + "\n")

if __name__ == "__main__":
    main()
