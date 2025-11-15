# Color Image Processing in Python

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Step 1: Define the script directory for relative paths
script_dir = Path(__file__).resolve().parent

def load_image(filename, flag=cv2.IMREAD_COLOR):
    img_path = script_dir / filename
    print("Loading:", img_path)
    img = cv2.imread(str(img_path), flag)
    if img is None:
        print("ERROR: Could not load image.")
        exit()
    return img
# LOAD COLOR IMAGE
image = load_image("IMG_7763.jpg", cv2.IMREAD_COLOR)

# Convert BGR (OpenCV default) to RGB for correct plotting
# Required because matplotlib expects RGB, otherwise image colors look inverted
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: RGB → Grayscale conversion
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 3: RGB ↔ HSV Conversion
image_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
image_hsv_to_rgb = cv2.cvtColor(image_hsv, cv2.COLOR_HSV2RGB)

# Step 4: Contrast stretching for each RGB channel
# Formula: stretched = ((channel - min) / (max - min)) * 255
def contrast_stretch(channel):
    min_val, max_val = np.min(channel), np.max(channel)
    stretched = ((channel - min_val) / (max_val - min_val)) * 255
    return stretched.astype(np.uint8)

r, g, b = cv2.split(image_rgb)
r_stretch = contrast_stretch(r)
g_stretch = contrast_stretch(g)
b_stretch = contrast_stretch(b)
contrast_stretched = cv2.merge((r_stretch, g_stretch, b_stretch))

# Step 5: Color Segmentation using HSV range
# Example: Extract only red color from the image
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])

mask1 = cv2.inRange(image_hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(image_hsv, lower_red2, upper_red2)
mask = mask1 | mask2

segmented_red = cv2.bitwise_and(image_rgb, image_rgb, mask=mask)

# Step 6: Display all results
plt.figure(figsize=(12, 8)) #plotting canvas

plt.subplot(2, 3, 1)
plt.imshow(image_rgb)
plt.title('Original RGB Image')
plt.axis('off')

plt.subplot(2, 3, 2)
plt.imshow(gray_image, cmap='gray')
plt.title('Grayscale Image')
plt.axis('off')

plt.subplot(2, 3, 3)
plt.imshow(image_hsv_to_rgb)
plt.title('HSV → RGB Conversion')
plt.axis('off')

plt.subplot(2, 3, 4)
plt.imshow(contrast_stretched)
plt.title('Contrast Stretched Image')
plt.axis('off')

plt.subplot(2, 3, 5)
plt.imshow(mask, cmap='gray')
plt.title('HSV Red Mask')
plt.axis('off')

plt.subplot(2, 3, 6)
plt.imshow(segmented_red)
plt.title('Segmented Red Region')
plt.axis('off')

plt.tight_layout()
plt.show()

# Step 7: Save outputs
cv2.imwrite('output_grayscale.jpg', gray_image)
cv2.imwrite('output_contrast_stretched.jpg', cv2.cvtColor(contrast_stretched, cv2.COLOR_RGB2BGR))
cv2.imwrite('output_segmented_red.jpg', cv2.cvtColor(segmented_red, cv2.COLOR_RGB2BGR))

print("✅ All processed images saved successfully.")
