import os
import json
import argparse
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import inspect
from transformers import AutoProcessor, GroundingDinoForObjectDetection
from huggingface_hub import snapshot_download
import torchvision.ops as ops

# Constants
MODEL_ID = "IDEA-Research/grounding-dino-tiny"
LOCAL_MODEL_PATH = "./local_model"
DATA_DIR = "./coco_data"
VAL_IMG_DIR = os.path.join(DATA_DIR, "val2017")
VAL_ANN_FILE = os.path.join(DATA_DIR, "annotations", "instances_val2017.json")
UNSEEN_CLASSES_FILE = "unseen_classes.txt"
LIMIT = 500

# Disable symlinks for Windows
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

# Experiment Configurations
DESCRIPTIONS = {
    "airplane": "a powered flying vehicle with fixed wings",
    "bus": "a large motor vehicle carrying passengers by road",
    "cat": "a small domesticated carnivorous mammal with soft fur",
    "dog": "a domestic animal that barks and is kept as a pet",
    "cow": "a large farm animal kept for milk or meat",
    "elephant": "a large gray mammal with a trunk and tusks",
    "umbrella": "a device for protection against rain or sun",
    "tie": "a long piece of cloth worn around the neck",
    "snowboard": "a board resembling a wide ski, used for sliding down snow-covered slopes",
    "skateboard": "a board with wheels used for riding",
    "cup": "a small bowl-shaped container for drinking",
    "knife": "a tool with a sharp blade used for cutting",
    "cake": "a sweet baked food made from flour and sugar",
    "couch": "a long upholstered seat for several people",
    "keyboard": "a panel of keys used to operate a computer"
}

SYNONYMS = {
    "airplane": ["aeroplane", "plane", "aircraft", "jet"],
    "bus": ["coach"],
    "cat": ["kitty", "feline", "kitten"],
    "dog": ["puppy", "canine"],
    "cow": ["cattle"],
    "elephant": ["elephant animal"],
    "umbrella": ["parasol"],
    "tie": ["necktie"],
    "snowboard": ["snow board"],
    "skateboard": ["skate board"],
    "cup": ["mug", "drinking cup"],
    "knife": ["blade"],
    "cake": ["dessert cake"],
    "couch": ["sofa", "settee", "divan"],
    "keyboard": ["computer keyboard"]
}

def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    if not os.path.exists(LOCAL_MODEL_PATH) or not os.listdir(LOCAL_MODEL_PATH):
        print(f"Downloading model to {LOCAL_MODEL_PATH}...")
        try:
            snapshot_download(repo_id=MODEL_ID, local_dir=LOCAL_MODEL_PATH, local_dir_use_symlinks=False)
        except Exception as e:
            print(f"Error downloading model: {e}")
            return None, None, None

    processor = AutoProcessor.from_pretrained(LOCAL_MODEL_PATH)
    model = GroundingDinoForObjectDetection.from_pretrained(LOCAL_MODEL_PATH).to(device)
    return processor, model, device

def validate_coco_data():
    if not os.path.exists(VAL_ANN_FILE):
        print(f"Error: COCO annotation file not found: {VAL_ANN_FILE}")
        print("Run: python prepare_dataset.py")
        return False
    if not os.path.exists(VAL_IMG_DIR) or not os.listdir(VAL_IMG_DIR):
        print(f"Error: COCO val image directory not found or empty: {VAL_IMG_DIR}")
        print("Run: python prepare_dataset.py")
        return False
    return True

def get_unseen_classes():
    if os.path.exists(UNSEEN_CLASSES_FILE):
        with open(UNSEEN_CLASSES_FILE, "r", encoding="utf-8") as f:
            classes = [line.strip() for line in f.readlines() if line.strip()]
        if classes:
            return classes

    return [
        "airplane", "bus", "cat", "dog", "cow", "elephant", "umbrella", "tie",
        "snowboard", "skateboard", "cup", "knife", "cake", "couch", "keyboard"
    ]

def get_prompt_and_mapping(class_names, prompt_type="names", use_synonyms=False):
    """
    Returns:
        text_prompt: str
        label_mapping: dict {prompt_label -> canonical_class_name}
    """
    prompt_parts = []
    label_mapping = {} # maps prompt term to canonical class name

    for name in class_names:
        # Base terms
        terms = [name]
        
        # Add synonyms if requested
        if use_synonyms and name in SYNONYMS:
            terms.extend(SYNONYMS[name])
            
        # Format terms based on prompt type
        for term in terms:
            if prompt_type == "names":
                prompt_text = term
            elif prompt_type == "template":
                prompt_text = f"a photo of a {term}"
            elif prompt_type == "description":
                # Only use description for the main name, not synonyms (usually)
                # But if we have synonyms, we might want to describe them too?
                # For simplicity, if description mode, we ignore synonyms or just use description for the base name.
                # Let's stick to base name description.
                if term == name and name in DESCRIPTIONS:
                    prompt_text = DESCRIPTIONS[name]
                else:
                    prompt_text = term # Fallback
            else:
                prompt_text = term
            
            prompt_parts.append(prompt_text)
            label_mapping[prompt_text] = name
            # Also map the raw term if the model outputs it (Grounding DINO usually outputs the phrase in the prompt)
            label_mapping[term] = name 

    text_prompt = " . ".join(prompt_parts) + " ."
    return text_prompt, label_mapping

def apply_nms(results, iou_threshold=0.5):
    """
    Apply NMS to results per image and per category.
    results: list of dicts
    """
    if not results:
        return []
        
    # Group by image_id
    img_results = {}
    for res in results:
        img_id = res['image_id']
        if img_id not in img_results:
            img_results[img_id] = []
        img_results[img_id].append(res)
        
    final_results = []
    
    for img_id, items in img_results.items():
        # Group by category_id
        cat_items = {}
        for item in items:
            cat_id = item['category_id']
            if cat_id not in cat_items:
                cat_items[cat_id] = {'boxes': [], 'scores': [], 'items': []}
            
            cat_items[cat_id]['boxes'].append(item['bbox']) # xywh
            cat_items[cat_id]['scores'].append(item['score'])
            cat_items[cat_id]['items'].append(item)
            
        for cat_id, data in cat_items.items():
            if not data['boxes']:
                continue
                
            # Convert xywh to xyxy for NMS
            boxes_xywh = torch.tensor(data['boxes'])
            boxes_xyxy = boxes_xywh.clone()
            boxes_xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2]
            boxes_xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3]
            
            scores = torch.tensor(data['scores'])
            
            keep_indices = ops.nms(boxes_xyxy, scores, iou_threshold)
            
            for idx in keep_indices:
                final_results.append(data['items'][idx])
                
    return final_results

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def try_get_font(size=18):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()

def draw_boxes(image, items, title=None):
    draw = ImageDraw.Draw(image)
    font = try_get_font(18)

    if title:
        draw.rectangle([0, 0, image.size[0], 28], fill=(0, 0, 0))
        draw.text((6, 4), title, fill=(255, 255, 255), font=font)

    for item in items:
        x1, y1, x2, y2 = item["box_xyxy"]
        color = item.get("color", (255, 0, 0))
        label = item.get("label", "")
        score = item.get("score", None)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        if score is None:
            text = label
        else:
            text = f"{label} {score:.3f}"

        if text:
            text_bbox = draw.textbbox((x1, y1), text, font=font)
            tw = text_bbox[2] - text_bbox[0]
            th = text_bbox[3] - text_bbox[1]
            draw.rectangle([x1, y1, x1 + tw + 6, y1 + th + 4], fill=color)
            draw.text((x1 + 3, y1 + 2), text, fill=(255, 255, 255), font=font)

    return image

def xywh_to_xyxy(box):
    x, y, w, h = box
    return [x, y, x + w, y + h]

def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    a_area = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = a_area + b_area - inter
    if union <= 0:
        return 0.0
    return inter / union

def infer_image(processor, model, device, image, text_prompt, label_mapping, box_threshold, text_threshold):
    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = [image.size[::-1]]
    sig = inspect.signature(processor.post_process_grounded_object_detection)
    threshold_param = "box_threshold" if "box_threshold" in sig.parameters else "threshold"
    kwargs = {
        threshold_param: box_threshold,
        "text_threshold": text_threshold,
        "target_sizes": target_sizes
    }

    results_processed = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        **kwargs
    )[0]

    scores = results_processed["scores"].detach().cpu().numpy()
    boxes = results_processed["boxes"].detach().cpu().numpy()
    if "text_labels" in results_processed:
        labels = results_processed["text_labels"]
    else:
        labels = results_processed["labels"]

    detections = []
    for score, label, box in zip(scores, labels, boxes):
        canonical_name = None
        if label in label_mapping:
            canonical_name = label_mapping[label]
        else:
            for map_key, map_val in label_mapping.items():
                if map_key and map_key in str(label):
                    canonical_name = map_val
                    break

        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        detections.append({
            "raw_label": str(label),
            "canonical_name": canonical_name,
            "score": float(score),
            "box_xyxy": [x1, y1, x2, y2]
        })

    return detections

def run_experiment(processor, model, device, class_names, experiment_name, prompt_type="names", use_synonyms=False, limit=LIMIT, box_threshold=0.25, text_threshold=0.25, nms_iou=0.5):
    print(f"\n--- Running Experiment: {experiment_name} ---")
    
    text_prompt, label_mapping = get_prompt_and_mapping(class_names, prompt_type, use_synonyms)
    print(f"Prompt (first 100 chars): {text_prompt[:100]}...")
    
    coco = COCO(VAL_ANN_FILE)
    img_ids = sorted(coco.getImgIds())
    
    if limit:
        img_ids = img_ids[:limit]
        
    # Map class name to COCO cat ID
    name_to_id = {}
    for name in class_names:
        ids = coco.getCatIds(catNms=[name])
        if ids:
            name_to_id[name] = ids[0]

    results = []
    
    print(f"Inference on {len(img_ids)} images...")
    for img_id in tqdm(img_ids):
        img_info = coco.loadImgs(img_id)[0]
        img_path = os.path.join(VAL_IMG_DIR, img_info['file_name'])
        
        try:
            image = Image.open(img_path).convert("RGB")
        except:
            continue
            
        detections = infer_image(processor, model, device, image, text_prompt, label_mapping, box_threshold, text_threshold)

        for det in detections:
            canonical_name = det["canonical_name"]
            if canonical_name and canonical_name in name_to_id:
                cat_id = name_to_id[canonical_name]
                x1, y1, x2, y2 = det["box_xyxy"]
                w = x2 - x1
                h = y2 - y1

                results.append({
                    "image_id": img_id,
                    "category_id": cat_id,
                    "bbox": [float(x1), float(y1), float(w), float(h)],
                    "score": float(det["score"])
                })

    # Apply NMS if using synonyms (or always, to be safe)
    if use_synonyms:
        print("Applying NMS...")
        results = apply_nms(results, iou_threshold=nms_iou)
        
    # Save results
    filename = f"results_{experiment_name}.json"
    with open(filename, "w") as f:
        json.dump(results, f)
        
    # Evaluate
    evaluate_results(filename, class_names, limit=limit)

def evaluate_results(result_file, unseen_classes, limit=LIMIT):
    cocoGt = COCO(VAL_ANN_FILE)
    try:
        with open(result_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list) or len(data) == 0:
            print(f"Evaluating {result_file} on Unseen Classes...")
            print("No detections in result file.")
            return
    except Exception as e:
        print(f"Error reading results: {e}")
        return

    try:
        cocoDt = cocoGt.loadRes(result_file)
    except Exception as e:
        print(f"Error loading results: {e}")
        return

    cocoEval = COCOeval(cocoGt, cocoDt, 'bbox')
    
    # Restrict to unseen classes
    cat_ids = []
    for name in unseen_classes:
        ids = cocoGt.getCatIds(catNms=[name])
        if ids:
            cat_ids.extend(ids)
            
    cocoEval.params.catIds = cat_ids
    cocoEval.params.imgIds = sorted(cocoGt.getImgIds())[:limit] if limit else sorted(cocoGt.getImgIds())
    
    print(f"Evaluating {result_file} on Unseen Classes...")
    cocoEval.evaluate()
    cocoEval.accumulate()
    cocoEval.summarize()

def pick_images_for_visualization(coco, class_names, per_class=1, max_img_scan=5000):
    picked = []
    img_ids = coco.getImgIds()
    img_ids = img_ids[:max_img_scan] if max_img_scan else img_ids
    for name in class_names:
        cat_ids = coco.getCatIds(catNms=[name])
        if not cat_ids:
            continue
        ann_ids = coco.getAnnIds(catIds=cat_ids)
        anns = coco.loadAnns(ann_ids)
        seen_img = []
        for ann in anns:
            seen_img.append(ann["image_id"])
            if len(seen_img) >= per_class:
                break
        for img_id in seen_img:
            if img_id not in picked:
                picked.append(img_id)
    return picked

def save_prompt_comparisons(processor, model, device, class_names, out_dir, img_ids, box_threshold, text_threshold):
    ensure_dir(out_dir)
    coco = COCO(VAL_ANN_FILE)

    experiments = [
        ("baseline_names", "names", False),
        ("template", "template", False),
        ("description", "description", False),
        ("synonyms", "names", True),
    ]

    for img_id in img_ids:
        img_info = coco.loadImgs(img_id)[0]
        img_path = os.path.join(VAL_IMG_DIR, img_info["file_name"])
        try:
            base_image = Image.open(img_path).convert("RGB")
        except Exception:
            continue

        for exp_name, prompt_type, use_synonyms in experiments:
            text_prompt, label_mapping = get_prompt_and_mapping(class_names, prompt_type=prompt_type, use_synonyms=use_synonyms)
            detections = infer_image(processor, model, device, base_image, text_prompt, label_mapping, box_threshold, text_threshold)

            draw_items = []
            for det in detections:
                if det["canonical_name"] in class_names:
                    draw_items.append({
                        "box_xyxy": det["box_xyxy"],
                        "label": det["canonical_name"],
                        "score": det["score"],
                        "color": (255, 0, 0)
                    })

            out_path = os.path.join(out_dir, f"{img_id}_{exp_name}.jpg")
            img_out = base_image.copy()
            draw_boxes(img_out, draw_items, title=f"{img_id} {exp_name}")
            img_out.save(out_path)

def find_failure_cases(processor, model, device, class_names, out_dir, scan_limit=800, max_cases=2, box_threshold=0.25, text_threshold=0.25, iou_threshold=0.5):
    ensure_dir(out_dir)
    coco = COCO(VAL_ANN_FILE)
    img_ids = sorted(coco.getImgIds())
    img_ids = img_ids[:scan_limit] if scan_limit else img_ids

    text_prompt, label_mapping = get_prompt_and_mapping(class_names, prompt_type="names", use_synonyms=False)
    name_to_id = {name: coco.getCatIds(catNms=[name])[0] for name in class_names if coco.getCatIds(catNms=[name])}

    saved = 0
    for img_id in tqdm(img_ids, desc="Searching failure cases"):
        img_info = coco.loadImgs(img_id)[0]
        img_path = os.path.join(VAL_IMG_DIR, img_info["file_name"])
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            continue

        gt_ann_ids = coco.getAnnIds(imgIds=[img_id], catIds=list(name_to_id.values()))
        if not gt_ann_ids:
            continue
        gt_anns = coco.loadAnns(gt_ann_ids)

        detections = infer_image(processor, model, device, image, text_prompt, label_mapping, box_threshold, text_threshold)
        pred_by_name = {}
        for det in detections:
            if det["canonical_name"] in class_names:
                pred_by_name.setdefault(det["canonical_name"], []).append(det)

        failures = []
        for ann in gt_anns:
            cat_id = ann["category_id"]
            cat = coco.loadCats([cat_id])[0]
            name = cat["name"]
            gt_xyxy = xywh_to_xyxy(ann["bbox"])
            preds = pred_by_name.get(name, [])
            ok = False
            for det in preds:
                if iou_xyxy(det["box_xyxy"], gt_xyxy) >= iou_threshold:
                    ok = True
                    break
            if not ok:
                failures.append({"name": name, "gt_xyxy": gt_xyxy})

        if not failures:
            continue

        draw_items = []
        for f in failures:
            draw_items.append({
                "box_xyxy": f["gt_xyxy"],
                "label": f"GT {f['name']}",
                "score": None,
                "color": (0, 200, 0)
            })

        for name, preds in pred_by_name.items():
            for det in preds:
                draw_items.append({
                    "box_xyxy": det["box_xyxy"],
                    "label": f"Pred {name}",
                    "score": det["score"],
                    "color": (255, 0, 0)
                })

        out_path = os.path.join(out_dir, f"{img_id}_failure.jpg")
        img_out = image.copy()
        draw_boxes(img_out, draw_items, title=f"{img_id} baseline failure")
        img_out.save(out_path)

        saved += 1
        if saved >= max_cases:
            break

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=LIMIT)
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--viz-count", type=int, default=3)
    parser.add_argument("--failure-cases", type=int, default=2)
    parser.add_argument("--failure-scan", type=int, default=800)
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    if not validate_coco_data():
        raise SystemExit(1)
    processor, model, device = load_model()
    unseen_classes = get_unseen_classes()
    
    if processor:
        # 1. Baseline (Names)
        run_experiment(
            processor, model, device, unseen_classes, "baseline",
            prompt_type="names",
            limit=args.limit,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_iou=args.nms_iou
        )
        
        # 2. Template
        run_experiment(
            processor, model, device, unseen_classes, "template",
            prompt_type="template",
            limit=args.limit,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_iou=args.nms_iou
        )
        
        # 3. Description
        run_experiment(
            processor, model, device, unseen_classes, "description",
            prompt_type="description",
            limit=args.limit,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_iou=args.nms_iou
        )
        
        # 4. Synonyms (Names + Synonyms + NMS)
        run_experiment(
            processor, model, device, unseen_classes, "synonyms",
            prompt_type="names",
            use_synonyms=True,
            limit=args.limit,
            box_threshold=args.box_threshold,
            text_threshold=args.text_threshold,
            nms_iou=args.nms_iou
        )

        if args.visualize:
            coco = COCO(VAL_ANN_FILE)
            focus_classes = ["couch", "tie", "snowboard", "airplane", "cat"]
            focus_classes = [c for c in focus_classes if c in unseen_classes]
            if not focus_classes:
                focus_classes = unseen_classes[:min(5, len(unseen_classes))]

            img_ids = pick_images_for_visualization(coco, focus_classes, per_class=1)
            img_ids = img_ids[:args.viz_count] if args.viz_count else img_ids
            save_prompt_comparisons(
                processor, model, device, unseen_classes,
                out_dir="./viz_comparison",
                img_ids=img_ids,
                box_threshold=args.box_threshold,
                text_threshold=args.text_threshold
            )
            find_failure_cases(
                processor, model, device, unseen_classes,
                out_dir="./failure_cases",
                scan_limit=args.failure_scan,
                max_cases=args.failure_cases,
                box_threshold=args.box_threshold,
                text_threshold=args.text_threshold
            )
