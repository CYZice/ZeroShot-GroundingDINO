
import json
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import os
import contextlib
import io

# Constants
VAL_ANN_FILE = "./coco_data/annotations/instances_val2017.json"
UNSEEN_CLASSES_FILE = "unseen_classes.txt"

def get_unseen_ids(coco):
    if os.path.exists(UNSEEN_CLASSES_FILE):
        with open(UNSEEN_CLASSES_FILE, "r") as f:
            names = [l.strip() for l in f.readlines() if l.strip()]
    else:
        names = ["airplane", "bus", "cat", "dog", "cow", "elephant", "umbrella", "tie", 
                 "snowboard", "skateboard", "cup", "knife", "cake", "couch", "keyboard"]
    
    cat_ids = []
    for name in names:
        ids = coco.getCatIds(catNms=[name])
        if ids:
            cat_ids.extend(ids)
    return cat_ids

def evaluate(result_file, cocoGt, cat_ids):
    if not os.path.exists(result_file):
        return None
        
    try:
        cocoDt = cocoGt.loadRes(result_file)
    except:
        return None
        
    cocoEval = COCOeval(cocoGt, cocoDt, 'bbox')
    cocoEval.params.catIds = cat_ids
    cocoEval.params.imgIds = sorted(cocoGt.getImgIds())[:500] # Assuming limit was 500 based on previous context
    
    # Suppress output
    with contextlib.redirect_stdout(io.StringIO()):
        cocoEval.evaluate()
        cocoEval.accumulate()
        cocoEval.summarize()
        
    return cocoEval.stats[0], cocoEval.stats[1] # mAP 0.5:0.95, AP50

cocoGt = COCO(VAL_ANN_FILE)
unseen_ids = get_unseen_ids(cocoGt)

files = {
    "Baseline (Names)": "results_baseline.json",
    "Template": "results_template.json",
    "Description": "results_description.json",
    "Synonyms (Imp.)": "results_synonyms.json"
}

print("| Experiment | mAP (0.5:0.95) | AP50 |")
print("|---|---|---|")
for name, f in files.items():
    res = evaluate(f, cocoGt, unseen_ids)
    if res:
        print(f"| {name} | {res[0]:.3f} | {res[1]:.3f} |")
    else:
        print(f"| {name} | N/A | N/A |")
