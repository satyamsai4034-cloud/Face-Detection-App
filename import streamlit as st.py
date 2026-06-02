import streamlit as st
import cv2
import numpy as np
from PIL import Image

# ==================================
# PAGE CONFIGURATION
# ==================================
st.set_page_config(
    page_title="Face Detection App",
    page_icon="😊",
    layout="centered"
)

# ==================================
# TITLE
# ==================================
st.title("😊 Face Detection App")

st.write("Upload an image to detect faces")

# ==================================
# LOAD FACE DETECTOR
# ==================================
@st.cache_resource
def load_cascade():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades +
        'haarcascade_frontalface_default.xml'
    )

face_cascade = load_cascade()

# ==================================
# FILE UPLOADER
# ==================================
uploaded_file = st.file_uploader(
    "Choose an Image",
    type=["jpg", "jpeg", "png"]
)

# ==================================
# FACE DETECTION
# ==================================
if uploaded_file is not None:

    # Read image
    image = Image.open(uploaded_file)

    # Convert PIL image to numpy array
    img = np.array(image)

    # Convert RGB to BGR
    img_bgr = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2BGR
    )

    # Convert to grayscale
    gray = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2GRAY
    )

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=8,
        minSize=(40, 40)
    )

    # Draw rectangles around faces
    for (x, y, w, h) in faces:

        cv2.rectangle(
            img_bgr,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            3
        )

    # Convert BGR back to RGB
    result = cv2.cvtColor(
        img_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Show output image
    st.image(
        result,
        caption="Detected Faces",
        use_container_width=True
    )

    # Show face count
    st.success(f"Faces Detected: {len(faces)}")
    