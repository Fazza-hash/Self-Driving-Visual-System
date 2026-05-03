import cv2
import numpy as np
import os
from hybrid_self_driving import (
    BGR_yellow_mask, BGR_white_mask, apply_gaussian_blur, apply_canny,
    region_of_interest, detect_lines, display_lines, fill_lane_area,
    BGR_grey_mask, objectDetection, combine_images
)

IMAGE_PATH = "OriginalImg.jpg"

OUTPUT_DIR = "output_images"

# Create output directory
if not os.path.exists(OUTPUT_DIR):
 os.makedirs(OUTPUT_DIR)

# Read and resize image
img = cv2.imread(IMAGE_PATH)
if img is None:
    print(f"Error: Could not read image at {IMAGE_PATH}")
    exit()
img = cv2.resize(img, (1300, 700))

COLOUR = [0, 255, 0]  # Green

# Stage 1: Original
cv2.imwrite(f"{OUTPUT_DIR}/01_original.png", img)
cv2.imshow("1. Original", img)

# Stage 2: Yellow + White Mask
yellow = BGR_yellow_mask(img)
white = BGR_white_mask(img)
yellow_white = yellow + white
cv2.imwrite(f"{OUTPUT_DIR}/02_yellow_white_mask.png", yellow_white)
cv2.imshow("2. Yellow + White Mask", yellow_white)

# Stage 3: Gaussian Blur
blur = apply_gaussian_blur(yellow_white)
cv2.imwrite(f"{OUTPUT_DIR}/03_gaussian_blur.png", blur)
cv2.imshow("3. Gaussian Blur", blur)

# Stage 4: Canny
canny = apply_canny(blur, 50, 150)
cv2.imwrite(f"{OUTPUT_DIR}/04_canny_edges.png", canny)
cv2.imshow("4. Canny Edges", canny)

# Stage 5: ROI
cropped = region_of_interest(canny)
cv2.imwrite(f"{OUTPUT_DIR}/05_region_of_interest.png", cropped)
cv2.imshow("5. Region of Interest", cropped)

# Stage 6: Hough Lines
lines = detect_lines(cropped)
line_blank = display_lines(np.zeros_like(img), lines)
#cv2.imwrite(f"{OUTPUT_DIR}/06_hough_lines_blank.png", line_blank)
cv2.imshow("6. Hough Lines (Blank)", line_blank)

line_overlay = display_lines(img.copy(), lines)
overlay = combine_images(img, line_overlay)
cv2.imwrite(f"{OUTPUT_DIR}/07_hough_lines_overlay.png", overlay)
cv2.imshow("7. Hough Lines (Overlay)", overlay)

# Stage 7: Lane Area Fill
road_area = img.copy()
road_area = fill_lane_area(road_area, lines, color=tuple(COLOUR))
cv2.imwrite(f"{OUTPUT_DIR}/08_lane_area_fill.png", road_area)
cv2.imshow("8. Lane Area Fill", road_area)

# Stage 8: CCA Object Detection
grey_mask = BGR_grey_mask(img)
combined_mask = yellow_white + grey_mask
cca_result = img.copy()
cca_result, cca_detected = objectDetection(road_area, combined_mask, cca_result, COLOUR)
cv2.imwrite(f"{OUTPUT_DIR}/09_cca_detection.png", cca_result)
cv2.imshow("9. CCA Detection", cca_result)

# Stage 9: Final Output
final = combine_images(img, line_overlay)
final = fill_lane_area(final, lines, color=(0, 255, 0))
if cca_detected:
    cv2.putText(final, "OBSTACLE DETECTED", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3, cv2.LINE_AA)
cv2.imwrite(f"{OUTPUT_DIR}/10_final_output.png", final)
cv2.imshow("10. FINAL OUTPUT", final)

print("Press any key on any window to close...")
cv2.waitKey(0)
cv2.destroyAllWindows()