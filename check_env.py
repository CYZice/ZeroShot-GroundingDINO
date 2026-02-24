import torch
print(f"Torch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")

try:
    import transformers
    print(f"Transformers: {transformers.__version__}")
except ImportError:
    print("Transformers: Not Installed")

try:
    import PIL
    print(f"Pillow: {PIL.__version__}")
except ImportError:
    print("Pillow: Not Installed")

try:
    import cv2
    print(f"OpenCV: {cv2.__version__}")
except ImportError:
    print("OpenCV: Not Installed")

try:
    import pycocotools
    print("pycocotools: Installed")
except ImportError:
    print("pycocotools: Not Installed")

try:
    import sklearn
    print(f"scikit-learn: {sklearn.__version__}")
except ImportError:
    print("scikit-learn: Not Installed")
