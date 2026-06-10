import cv2
import numpy as np
from app.utils import CLASSES

def load_model(prototxt_path: str, caffemodel_path: str):
    """Loads the MobileNet-SSD pre-trained model."""
    print(f"[INFO] Loading network model from {prototxt_path} and {caffemodel_path}...")
    net = cv2.dnn.readNetFromCaffe(prototxt_path, caffemodel_path)
    return net

def detect_objects(image_path: str, net, confidence_threshold: float = 0.80) -> tuple[np.ndarray, list[dict]]:
    """
    Ingests an image, pre-processes it into a blob, runs it through the model,
    filters by confidence threshold, and draws bounding boxes on the image.
    
    Args:
        image_path: Path to the input image file.
        net: The loaded Caffe network.
        confidence_threshold: Minimum confidence score (default 0.80 / 80%).
        
    Returns:
        tuple containing (annotated_image, list_of_detections)
    """
    # Load original image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image from path: {image_path}")

    (h_orig, w_orig) = image.shape[:2]

    # Step 1: Pre-processing & Blob Construction
    # MobileNet-SSD expectations: scale 0.007843 (1/127.5), size 300x300, mean subtraction 127.5
    blob = cv2.dnn.blobFromImage(
        image, 
        scalefactor=0.007843, 
        size=(300, 300), 
        mean=(127.5, 127.5, 127.5), 
        swapRB=False,
        crop=False
    )
    print(f"[INFO] Ingestion complete. 4D Blob dimensions: {blob.shape}")

    # Step 2: Processing (Forward pass)
    net.setInput(blob)
    detections = net.forward()

    results = []
    # Copy image to draw bounding boxes on
    annotated_image = image.copy()

    # Loop over the detections
    # detections shape: [1, 1, number of detections, 7]
    num_detections = detections.shape[2]
    
    for i in range(num_detections):
        # Extract the confidence associated with the prediction
        confidence = float(detections[0, 0, i, 2])

        # Step 3: Confidence Filtering (80% Gate)
        if confidence >= confidence_threshold:
            # Extract class index
            class_id = int(detections[0, 0, i, 1])
            class_name = CLASSES[class_id]

            # Step 4: Output & Visual Translation
            # The detections are normalized coordinates in [0, 1]
            box = detections[0, 0, i, 3:7] * np.array([w_orig, h_orig, w_orig, h_orig])
            (x_start, y_start, x_end, y_end) = box.astype("int")

            # Calculate width and height
            w_box = x_end - x_start
            h_box = y_end - y_start

            # Store the detection result
            results.append({
                "class_id": class_id,
                "class_name": class_name,
                "confidence": confidence,
                "box": (x_start, y_start, w_box, h_box)
            })

            # Draw the bounding box and class label on the image
            print(f"[SUCCESS] Detected {class_name} with confidence {confidence * 100:.2f}% at box: [X={x_start}, Y={y_start}, W={w_box}, H={h_box}]")
            
            # Draw rectangle (bounding box)
            # Use vibrant colors (e.g., cyan/vivid red) to make the visual overlay look premium
            cv2.rectangle(annotated_image, (x_start, y_start), (x_end, y_end), (0, 255, 255), 2)
            
            # Create a label with class name and confidence percentage
            label = f"{class_name}: {confidence * 100:.1f}%"
            
            # Setup font and text size for premium drawing layout
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            label_size, base_line = cv2.getTextSize(label, font, font_scale, thickness)
            
            # Ensure text is not clipped if too close to the top edge
            y_label_start = max(y_start, label_size[1] + 10)
            
            # Draw label background box
            cv2.rectangle(
                annotated_image, 
                (x_start, y_label_start - label_size[1] - 5), 
                (x_start + label_size[0] + 5, y_label_start + base_line - 5), 
                (0, 255, 255), 
                cv2.FILLED
            )
            
            # Draw text inside box
            cv2.putText(
                annotated_image, 
                label, 
                (x_start + 2, y_label_start - 3), 
                font, 
                font_scale, 
                (0, 0, 0), 
                thickness, 
                lineType=cv2.LINE_AA
            )

    return annotated_image, results
