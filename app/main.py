import os
import argparse
from app.utils import ensure_assets
from app.detector import load_model, detect_objects

def main():
    parser = argparse.ArgumentParser(description="DecodeLabs Project 4: MobileNet-SSD Object Detector")
    parser.add_argument(
        "--image", 
        type=str, 
        default=None, 
        help="Path to the input image. If not specified, the default sample image will be downloaded and used."
    )
    parser.add_argument(
        "--confidence", 
        type=float, 
        default=0.80, 
        help="Confidence threshold for detections (default: 0.80)"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="data/output.jpg", 
        help="Path where the output annotated image will be saved (default: data/output.jpg)"
    )
    args = parser.parse_args()

    print("=" * 70)
    print("      DECODELABS PROJECT 4: OBJECT DETECTION PIPELINE (80% GATE)")
    print("=" * 70)

    # Ensure all required assets exist (downloads models and sample image if missing)
    try:
        prototxt_path, caffemodel_path, sample_img_path = ensure_assets()
    except Exception as e:
        print(f"[FATAL] Failed to download or verify model assets: {e}")
        return

    # Choose input image
    image_path = args.image if args.image else sample_img_path
    if not os.path.exists(image_path):
        print(f"[FATAL] Specified image does not exist: {image_path}")
        return

    print(f"[INFO] Input Image: {image_path}")
    print(f"[INFO] Confidence Gate: >= {args.confidence * 100:.1f}%")
    print(f"[INFO] Output Path: {args.output}")

    # Load model
    try:
        net = load_model(prototxt_path, caffemodel_path)
    except Exception as e:
        print(f"[FATAL] Failed to load the Caffe network model: {e}")
        return

    # Run detection
    print("[INFO] Processing image...")
    try:
        annotated_image, detections = detect_objects(image_path, net, args.confidence)
    except Exception as e:
        print(f"[FATAL] An error occurred during object detection: {e}")
        return

    # Print summary results to console
    print("\n" + "-" * 50)
    print(f" DETECTION SUMMARY (Total: {len(detections)} objects)")
    print("-" * 50)
    
    if not detections:
        print("[WARNING] No objects detected with confidence >= 80%.")
    else:
        for idx, det in enumerate(detections, 1):
            x, y, w, h = det["box"]
            print(f" {idx}. {det['class_name'].upper()}")
            print(f"    Confidence: {det['confidence'] * 100:.2f}%")
            print(f"    Bounding Box: Origin=(X:{x}, Y:{y}), Dimensions=(W:{w}, H:{h})")
            print("-" * 50)

    # Save output image
    try:
        os.makedirs(os.path.dirname(args.output), exist_ok=True)
        cv2_write_status = False
        import cv2
        cv2_write_status = cv2.imwrite(args.output, annotated_image)
        if cv2_write_status:
            print(f"\n[SUCCESS] Saved annotated image to: {args.output}")
        else:
            print(f"\n[ERROR] OpenCV failed to write image to: {args.output}")
    except Exception as e:
        print(f"\n[ERROR] Failed to save output image: {e}")

    print("=" * 70)

if __name__ == "__main__":
    main()
