import cv2
import numpy as np
from PIL import Image, ImageFilter

IMG_SIZE = 256

def create_pair(img_path):
    img = Image.open(img_path).convert("L")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    target = clahe.apply(img_array)

    target_pil = Image.fromarray(target)
    blurred = target_pil.filter(ImageFilter.GaussianBlur(radius=3))

    blurred_array = np.array(blurred)
    noise = np.random.normal(0, 25, blurred_array.shape)
    degraded = blurred_array + noise
    degraded = np.clip(degraded, 0, 255).astype(np.uint8)

    return degraded, target

# Replace this with the path to any clean X-ray image you already have on your laptop
degraded, target = create_pair("path_to_any_clean_xray.jpeg")

Image.fromarray(degraded).save("test_degraded.png")
print("Saved test_degraded.png — ready to upload!")