import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
import os

# Create outputs folder if not exists
if not os.path.exists("outputs"):
    os.makedirs("outputs")

# Title
st.title("🚀 AI Object Detection System")

# Load YOLO model
model = YOLO("yolov8n.pt")

# Confidence slider
conf = st.slider("🎯 Confidence Threshold", 0.1, 1.0, 0.3)

# File uploader
uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    
    # Convert file to OpenCV format
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    # Run detection
    with st.spinner("🔍 Detecting objects..."):
        results = model(image, conf=conf)

    boxes = results[0].boxes

    object_counts = {}

    if boxes is not None:
        names = model.names
        
        for box in boxes:
            cls_id = int(box.cls)
            confidence = float(box.conf)

            # Filter weak detections
            if confidence > conf:
                label = names[cls_id]
                object_counts[label] = object_counts.get(label, 0) + 1

    total_objects = sum(object_counts.values())

    # Annotated image
    output = results[0].plot()

    # Save output
    output_path = "outputs/result.jpg"
    cv2.imwrite(output_path, output)

    # Show image
    st.image(output, channels="BGR", caption="🖼️ Detected Image")

    # Show total count
    st.subheader(f"🔢 Total Objects Detected: {total_objects}")

    # Show object-wise count
    st.subheader("📊 Object-wise Count:")
    if object_counts:
        for obj, count in object_counts.items():
            st.write(f"👉 {obj}: {count}")
    else:
        st.write("No objects detected")

    # Download button
    with open(output_path, "rb") as file:
        st.download_button(
            label="⬇️ Download Result Image",
            data=file,
            file_name="result.jpg",
            mime="image/jpeg"
        )