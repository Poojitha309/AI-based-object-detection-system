from ultralytics import YOLO
import cv2

# Load model
model = YOLO("yolov8n.pt")

# Load image
image = cv2.imread("test.jpg")

# Detect objects
results = model(image)

# Show output
output = results[0].plot()
cv2.imshow("Detection", output)
cv2.waitKey(0)
cv2.destroyAllWindows()