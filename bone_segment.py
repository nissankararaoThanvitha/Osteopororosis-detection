import cv2
import numpy as np

# Read image
img = cv2.imread("knee_xray.png", cv2.IMREAD_GRAYSCALE)

# ---------- Step 1: Remove black borders ----------
_, thresh = cv2.threshold(img, 15, 255, cv2.THRESH_BINARY)
coords = cv2.findNonZero(thresh)
x, y, w, h = cv2.boundingRect(coords)

roi = img[y:y+h, x:x+w]

# ---------- Step 2: Find joint line ----------
# Threshold bone
_, bone = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Count bone pixels in each row
profile = bone.sum(axis=1) / 255

# Search only middle part of image
start = int(0.2 * len(profile))
end = int(0.9 * len(profile))

# Row with minimum bone width → joint line
joint_row = start + np.argmin(profile[start:end])

# ---------- Step 3: Split image ----------
padding = 15

femur = roi[:joint_row + padding, :]
tibia = roi[max(0, joint_row - padding):, :]

# ---------- Step 4: Save ----------
cv2.imwrite("femur.png", femur)
cv2.imwrite("tibia.png", tibia)

# ---------- Optional: Show split ----------
annot = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
cv2.line(annot, (0, joint_row), (roi.shape[1], joint_row), (0, 255, 0), 2)

cv2.imshow("Joint Line", annot)
cv2.waitKey(0)
cv2.destroyAllWindows()
