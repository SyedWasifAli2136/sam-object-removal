import torch
import numpy as np
from segment_anything import sam_model_registry, SamPredictor
from PIL import Image
import cv2

def segment_and_remove_objects(image_path):
    # Load SAM model
    sam_checkpoint = "sam_vit_h_4b8939.pth"
    model_type = "vit_h"
    device = "cuda"

    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    predictor = SamPredictor(sam)

    # Load image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    predictor.set_image(image)

    # Interactive segmentation
    input_point = np.array([[250, 250]])  # Coordinates of TV
    input_label = np.array([1])  # Foreground point

    masks, scores, logits = predictor.predict(
        point_coords=input_point,
        point_labels=input_label,
        multimask_output=True
    )

    # Choose best mask
    best_mask = masks[np.argmax(scores)]

    # Inpainting
    result = cv2.inpaint(image, best_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)

    return result