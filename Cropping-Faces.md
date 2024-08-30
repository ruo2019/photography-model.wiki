```Python
import os
import cv2
from mtcnn import MTCNN

# Initialize MTCNN face detector
detector = MTCNN()

# Define paths
input_folder = 'pics'
output_folder = 'pics_resized'

# Create the output directory if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Loop over all files in the input directory
for filename in os.listdir(input_folder):
    if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        # Read the image
        img_path = os.path.join(input_folder, filename)
        img = cv2.imread(img_path)

        # Detect faces in the image using MTCNN
        faces = detector.detect_faces(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        if len(faces) > 0:
            # Get the coordinates of the first face found
            x, y, width, height = faces[0]['box']

            # Calculate the center of the face
            cx, cy = x + width//2, y + height//2

            # Define the size of the square (largest side of the face bounding box)
            square_size = max(width, height)

            # Calculate the square's top-left corner
            top_left_x = max(cx - square_size//2, 0)
            top_left_y = max(cy - square_size//2, 0)

            # Crop the square region around the face
            cropped_face = img[top_left_y:top_left_y+square_size, top_left_x:top_left_x+square_size]

            # Resize the cropped face to 224x224
            resized_face = cv2.resize(cropped_face, (224, 224))

            # Save the resized face to the output folder
            output_path = os.path.join(output_folder, filename)
            cv2.imwrite(output_path, resized_face)

```