import cv2
import numpy as np
import os
from pathlib import Path

def analyze_all_images():
    """Comprehensive analysis of the dataset to recommend the best technique."""
    
    # Check all images in root and input_images
    all_images = []
    
    # Root directory images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    root_files = [f for f in Path('.').iterdir() 
                  if f.suffix.lower() in image_extensions and f.name.startswith(('1928768', '10348811', '14068432'))]
    all_images.extend(root_files)
    
    # Input folder images
    if os.path.exists('input_images'):
        input_files = [f for f in Path('input_images').iterdir() 
                      if f.suffix.lower() in image_extensions]
        all_images.extend(input_files)
    
    print(f"Analyzing {len(all_images)} images in dataset...\n")
    
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    face_count = 0
    has_people = 0
    has_roads = 0
    has_vehicles = 0
    has_text_signs = 0
    
    for img_path in all_images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
            
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Face detection
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        if len(faces) > 0:
            face_count += len(faces)
            has_people += 1
        
        # Simple heuristics for other content
        # Check for horizontal lines (roads)
        edges = cv2.Canny(gray, 50, 150)
        h_lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=100, maxLineGap=10)
        if h_lines is not None and len(h_lines) > 5:
            has_roads += 1
        
        # Check for rectangular shapes (signs, vehicles)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        rect_count = 0
        for c in contours:
            if cv2.contourArea(c) > 1000:
                rect = cv2.minAreaRect(c)
                if rect[1][0] > 0 and rect[1][1] > 0:
                    area = rect[1][0] * rect[1][1]
                    if area > 10000:
                        rect_count += 1
        if rect_count > 3:
            has_text_signs += 1
    
    print("=== DATASET ANALYSIS RESULTS ===\n")
    print(f"Total images: {len(all_images)}")
    print(f"Images with faces: {has_people}")
    print(f"Total faces detected: {face_count}")
    print(f"Images with road-like features: {has_roads}")
    print(f"Images with signs/vehicles: {has_text_signs}")
    print()
    
    # Recommendations
    print("=== RECOMMENDED TECHNIQUE ===")
    print()
    
    if face_count > 0:
        print("✅ PRIMARY RECOMMENDATION: Face Detection & Recognition")
        print("   └─ Most applicable technique: Face Detection")
        print("   └─ Best for your dataset because:")
        print("      • You have images with faces in your dataset")
        print("      • Face detection is the foundation for:")
        print("        - Photo album organization")
        print("        - Face recognition")
        print("        - Eigen faces")
        print("        - Active appearance models")
        print()
        print("   Alternative options:")
        print("   2️⃣ Foreground-Background Separation")
        print("      └─ Works on any dataset")
        print("      └─ Useful for isolating people/objects")
        print()
    elif has_roads > 0 or has_text_signs > 0:
        print("✅ PRIMARY RECOMMENDATION: In-Vehicle Vision Techniques")
        print("   └─ Most applicable: Road Detection & Sign Recognition")
        print("   └─ Best for your dataset because:")
        print("      • Images contain road-like features")
        print("      • Can detect road markings and signs")
        print()
    else:
        print("✅ PRIMARY RECOMMENDATION: Foreground-Background Separation")
        print("   └─ Most versatile technique for your dataset")
        print("   └─ Works on any image content")
        print("   └─ Foundation for:")
        print("      - Object detection")
        print("      - Tracking")
        print("      - Surveillance applications")
        print()
        print("   Alternative: Face Detection (if dataset contains faces)")
        print()

if __name__ == "__main__":
    analyze_all_images()

