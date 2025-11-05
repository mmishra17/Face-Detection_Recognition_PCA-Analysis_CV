import cv2
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

def detect_faces(image_path, scale_factor=1.1, min_neighbors=4):
    """
    Detect faces in an image using Haar Cascade classifier.
    
    Args:
        image_path: Path to input image
        scale_factor: Parameter specifying how much the image size is reduced at each image scale
        min_neighbors: Parameter specifying how many neighbors each candidate rectangle should have
    
    Returns:
        img: Original image (BGR)
        faces: List of detected faces as (x, y, w, h) tuples
        gray: Grayscale version of image
    """
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image at {image_path}")
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Load face cascade classifier
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=scale_factor, 
        minNeighbors=min_neighbors,
        minSize=(30, 30)
    )
    
    return img, faces, gray


def draw_faces(img, faces, color=(0, 255, 0), thickness=2):
    """
    Draw rectangles around detected faces.
    
    Args:
        img: Image to draw on
        faces: List of faces as (x, y, w, h) tuples
        color: BGR color for rectangles
        thickness: Thickness of rectangle lines
    
    Returns:
        img_with_faces: Image with rectangles drawn
    """
    img_with_faces = img.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(img_with_faces, (x, y), (x+w, y+h), color, thickness)
        # Add label
        cv2.putText(img_with_faces, 'Face', (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img_with_faces


def process_image(image_path, output_path=None, visualize=True):
    """
    Process a single image for face detection.
    
    Args:
        image_path: Path to input image
        output_path: Path to save output (if None, won't save)
        visualize: Whether to display results
    
    Returns:
        faces: List of detected faces
        face_count: Number of faces detected
    """
    img, faces, gray = detect_faces(image_path)
    face_count = len(faces)
    
    # Draw faces on image
    img_with_faces = draw_faces(img, faces)
    
    # Visualize results
    fig = plt.figure(figsize=(14, 5))
    
    plt.subplot(1, 3, 1)
    plt.title(f"Original Image\n({face_count} face(s) detected)", fontsize=12, fontweight='bold')
    # Convert BGR to RGB for matplotlib
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.axis('off')
    
    plt.subplot(1, 3, 2)
    plt.title("Grayscale Image", fontsize=12)
    plt.imshow(gray, cmap='gray')
    plt.axis('off')
    
    plt.subplot(1, 3, 3)
    plt.title("Face Detection Result", fontsize=12, fontweight='bold')
    img_faces_rgb = cv2.cvtColor(img_with_faces, cv2.COLOR_BGR2RGB)
    plt.imshow(img_faces_rgb)
    plt.axis('off')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Results saved to: {output_path}")
    
    if visualize:
        plt.show()
    else:
        plt.close()
    
    return faces, face_count


def process_folder(input_folder, output_folder):
    """
    Process all images in input folder and save results to output folder.
    
    Args:
        input_folder: Path to folder containing input images
        output_folder: Path to folder where results will be saved
    """
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Supported image formats
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Get all image files from input folder
    input_path = Path(input_folder)
    image_files = [f for f in input_path.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No image files found in {input_folder}")
        return
    
    print(f"Found {len(image_files)} image(s) to process...")
    print()
    
    total_faces = 0
    images_with_faces = 0
    
    # Process each image
    for img_file in image_files:
        print(f"Processing: {img_file.name}")
        try:
            output_path = os.path.join(output_folder, f"{img_file.stem}_face_detection.png")
            faces, face_count = process_image(
                str(img_file), 
                output_path=output_path, 
                visualize=False
            )
            
            total_faces += face_count
            if face_count > 0:
                images_with_faces += 1
            
            print(f"  [OK] Detected {face_count} face(s)")
            print(f"  [OK] Saved results to {output_path}")
            print()
            
        except Exception as e:
            print(f"  [ERROR] Error processing {img_file.name}: {str(e)}")
            print()
    
    print("=" * 50)
    print(f"SUMMARY:")
    print(f"  Total images processed: {len(image_files)}")
    print(f"  Images with faces: {images_with_faces}")
    print(f"  Total faces detected: {total_faces}")
    print(f"  Results saved to: {output_folder}")
    print("=" * 50)


if __name__ == "__main__":
    # Default folders
    input_folder = "input_images"
    output_folder = "face_detection_results"
    
    # Process all images in input folder
    if os.path.exists(input_folder):
        process_folder(input_folder, output_folder)
    else:
        print(f"Input folder '{input_folder}' not found.")
        print("Please create an input_images folder and add some images to process.")
        print("\nExample usage:")
        print("  process_image('path/to/image.jpg', 'output.png', visualize=True)")

