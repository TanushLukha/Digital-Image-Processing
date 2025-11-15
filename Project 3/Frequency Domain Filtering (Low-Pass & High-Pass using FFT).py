# Frequency Domain Filtering using FFT

import cv2
import numpy as np
import matplotlib.pyplot as plt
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
# LOAD INPUT
image = load_image("input.jpg", cv2.IMREAD_GRAYSCALE)

# Step 2: Compute 2D FFT and shift zero frequency to center
f = np.fft.fft2(image)
fshift = np.fft.fftshift(f)
magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1)

# Step 3: Create frequency-domain filters
rows, cols = image.shape
crow, ccol = rows // 2, cols // 2

# Define cutoff radius
D0 = 50

# Ideal Low Pass Filter
ideal_lpf = np.zeros((rows, cols), np.float32)
cv2.circle(ideal_lpf, (ccol, crow), D0, 1)

# Ideal High Pass Filter (complement)
ideal_hpf = 1 - ideal_lpf

# Butterworth Low Pass Filter
def butterworth_lowpass(d, D0, n):
    return 1 / (1 + (d / D0) ** (2 * n))

# Distance matrix
u = np.arange(rows)
v = np.arange(cols)
U, V = np.meshgrid(u - crow, v - ccol, indexing='ij')
D = np.sqrt(U ** 2 + V ** 2)

butter_lpf = butterworth_lowpass(D, D0, 2)
butter_hpf = 1 - butter_lpf

# Step 4: Apply filters
def apply_filter(filter_mask):
    f_filtered = fshift * filter_mask
    f_ishift = np.fft.ifftshift(f_filtered)
    img_back = np.fft.ifft2(f_ishift)
    img_back = np.abs(img_back)
    return img_back

ideal_low_result = apply_filter(ideal_lpf)
ideal_high_result = apply_filter(ideal_hpf)
butter_low_result = apply_filter(butter_lpf)
butter_high_result = apply_filter(butter_hpf)

# Step 5: Display results
plt.figure(figsize=(12, 10))

plt.subplot(3, 3, 1)
plt.imshow(image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(3, 3, 2)
plt.imshow(magnitude_spectrum, cmap='gray')
plt.title('Magnitude Spectrum')
plt.axis('off')

plt.subplot(3, 3, 3)
plt.imshow(ideal_lpf, cmap='gray')
plt.title('Ideal LPF Mask')
plt.axis('off')

plt.subplot(3, 3, 4)
plt.imshow(ideal_low_result, cmap='gray')
plt.title('Ideal LPF Result (Smoothed)')
plt.axis('off')

plt.subplot(3, 3, 5)
plt.imshow(ideal_high_result, cmap='gray')
plt.title('Ideal HPF Result (Edges)')
plt.axis('off')

plt.subplot(3, 3, 6)
plt.imshow(butter_low_result, cmap='gray')
plt.title('Butterworth LPF Result')
plt.axis('off')

plt.subplot(3, 3, 7)
plt.imshow(butter_high_result, cmap='gray')
plt.title('Butterworth HPF Result')
plt.axis('off')

plt.tight_layout()
plt.show()

# Step 6: Save results
cv2.imwrite('output_ideal_lowpass.jpg', ideal_low_result)
cv2.imwrite('output_ideal_highpass.jpg', ideal_high_result)
cv2.imwrite('output_butter_lowpass.jpg', butter_low_result)
cv2.imwrite('output_butter_highpass.jpg', butter_high_result)

print("✅ Frequency Domain Filtering completed and results saved.")
