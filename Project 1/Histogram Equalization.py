import cv2                      # OpenCV library for image processing
import numpy as np              # NumPy for numerical operations
import matplotlib.pyplot as plt # Matplotlib for plotting histograms and images
from pathlib import Path

# Step 1: Define the script directory for relative paths
script_dir = Path(__file__).resolve().parent

def load_image(filename, flag=cv2.IMREAD_GRAYSCALE):
    img_path = script_dir / filename
    print("Loading:", img_path)
    img = cv2.imread(str(img_path), flag)
    if img is None:
        print("ERROR: Could not load image.")
        exit()
    return img
# LOAD IMAGE
image = load_image("Unequalized_Hawkes_Bay_NZ.jpg", cv2.IMREAD_GRAYSCALE)

# Step 2: Calculate the original histogram
hist_original = cv2.calcHist([image], [0], None, [256], [0, 256])

# Step 3: Apply Histogram Equalization
equalized_image = cv2.equalizeHist(image)

# Step 4: Calculate histogram after transformation
hist_equalized = cv2.calcHist([equalized_image], [0], None, [256], [0, 256])

# Step 5: Display images and their histograms
plt.figure(figsize=(12, 6))

# Original image and histogram
plt.subplot(2, 2, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.plot(hist_original, color='black')
plt.title('Original Histogram')
plt.xlabel('Pixel Intensity')
plt.ylabel('Frequency')

# Equalized image and histogram
plt.subplot(2, 2, 3)
plt.imshow(equalized_image, cmap='gray')
plt.title('Histogram Equalized Image')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.plot(hist_equalized, color='black')
plt.title('Equalized Histogram')
plt.xlabel('Pixel Intensity')
plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# Step 6: Optionally, save the result
cv2.imwrite('equalized_output.jpg', equalized_image)

print("Histogram equalization completed and saved as 'equalized_output.jpg'.")
