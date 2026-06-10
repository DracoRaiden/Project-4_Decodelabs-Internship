import os
import requests

# Standard 21-class list for MobileNet-SSD (PASCAL VOC classes + background)
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat",
    "bottle", "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# URLs for MobileNet-SSD files
PROTOTXT_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
MODEL_URL = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"
# Standard sample image from the same MobileNet-SSD repository
SAMPLE_IMAGE_URL = "https://raw.githubusercontent.com/pjreddie/darknet/master/data/dog.jpg"

def download_file(url: str, dest_path: str):
    """Downloads a file from a URL to the destination path if it doesn't exist."""
    if os.path.exists(dest_path):
        print(f"[INFO] File already exists: {dest_path}")
        return

    print(f"[INFO] Downloading {url} to {dest_path}...")
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        with open(dest_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        print(f"[INFO] Download completed: {dest_path}")
    except Exception as e:
        print(f"[ERROR] Failed to download {url}: {e}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        raise

def ensure_assets(models_dir: str = "models", data_dir: str = "data") -> tuple[str, str, str]:
    """
    Ensures that the prototxt, caffemodel, and a sample image are downloaded.
    Returns:
        tuple containing (prototxt_path, caffemodel_path, sample_image_path)
    """
    prototxt_path = os.path.join(models_dir, "MobileNetSSD_deploy.prototxt")
    caffemodel_path = os.path.join(models_dir, "MobileNetSSD_deploy.caffemodel")
    sample_image_path = os.path.join(data_dir, "sample.jpg")

    # Download model structure and weights
    download_file(PROTOTXT_URL, prototxt_path)
    download_file(MODEL_URL, caffemodel_path)
    
    # Download sample image
    download_file(SAMPLE_IMAGE_URL, sample_image_path)

    return prototxt_path, caffemodel_path, sample_image_path
