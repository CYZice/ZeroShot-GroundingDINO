# Zero-Shot Object Detection Implementation Plan

## 1. Environment Setup (环境配置)
- [x] Install PyTorch (CUDA version)
- [x] Install Transformers, Pillow, OpenCV, Pycocotools
- [x] Verify GPU availability (`torch.cuda.is_available()`)

## 2. Baseline Implementation (基线复现)
- [x] Create `baseline.py` for single image inference
- [x] Load `IDEA-Research/grounding-dino-tiny` model
- [x] Implement visualization of detection results
- [x] Test with sample images

## 3. Dataset & Evaluation (数据集与评测)
- [x] Download COCO 2014 Validation images & annotations
- [x] Filter annotations for the 15 Unseen classes
- [x] Implement evaluation script (`eval_coco.py`)
    - [x] Load COCO ground truth
    - [x] Run inference on relevant images
    - [x] Calculate mAP using `pycocotools`

## 4. Prompt Engineering (提示词工程)
- [x] Implement "Pure Class Name" prompt strategy
- [x] Implement "Template Sentence" prompt strategy (`a photo of a ...`)
- [x] Implement "Fine-grained Description" prompt strategy
    - [x] Create description dictionary for 15 classes
- [x] Run evaluation for all 3 strategies and record mAP

## 5. Improvement: Synonym Expansion (同义词扩展)
- [x] Define synonym dictionary for 15 classes
- [x] Modify inference logic to handle multiple synonyms per class
- [x] Implement NMS (Non-Maximum Suppression) to merge synonym detections
- [x] Evaluate and compare with baseline

## 6. Report & Delivery (报告与交付)
- [x] Generate visualization comparisons
- [x] Analyze failure cases
- [x] Compile final report (Markdown/PDF)
