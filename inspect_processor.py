from transformers import AutoProcessor
import inspect

model_id = "IDEA-Research/grounding-dino-tiny"
local_model_path = "./local_model"
try:
    processor = AutoProcessor.from_pretrained(local_model_path)
    print(f"Processor class: {type(processor)}")
    if hasattr(processor, "post_process_grounded_object_detection"):
        sig = inspect.signature(processor.post_process_grounded_object_detection)
        print(f"Signature: {sig}")
    else:
        print("Method post_process_grounded_object_detection not found")
except Exception as e:
    print(e)
