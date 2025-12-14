import os
import cv2
import numpy as np
import glob
from collections import defaultdict
import xml.etree.ElementTree as ET

# Base path
base_path = r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\PCB_DATASET"

# Defect categories
categories = ['Missing_hole', 'Mouse_bite', 'Open_circuit', 'Short', 'Spur', 'Spurious_copper']

print("=" * 80)
print("DETAILED IMAGE PROPERTIES ANALYSIS")
print("=" * 80)

# Analyze image dimensions and properties
print("\n1. IMAGE DIMENSION ANALYSIS:")
print("-" * 80)

all_dimensions = []
category_dimensions = defaultdict(list)

for category in categories:
    images_path = os.path.join(base_path, 'images', category)
    if os.path.exists(images_path):
        # Sample first 5 images from each category
        images = glob.glob(os.path.join(images_path, '*.jpg'))[:5]
        
        for img_path in images:
            img = cv2.imread(img_path)
            if img is not None:
                h, w, c = img.shape
                all_dimensions.append((w, h))
                category_dimensions[category].append((w, h))

print(f"Sample image dimensions (width x height):")
for category in categories:
    if category_dimensions[category]:
        dims = category_dimensions[category]
        print(f"  {category:20s}: {dims[0]} (sample)")

# Calculate statistics
if all_dimensions:
    widths = [d[0] for d in all_dimensions]
    heights = [d[1] for d in all_dimensions]
    
    print(f"\nDimension Statistics (from sampled images):")
    print(f"  Width  - Min: {min(widths):4d}, Max: {max(widths):4d}, Mean: {np.mean(widths):.1f}")
    print(f"  Height - Min: {min(heights):4d}, Max: {max(heights):4d}, Mean: {np.mean(heights):.1f}")

# Analyze annotation file structure
print("\n2. ANNOTATION FILE STRUCTURE:")
print("-" * 80)

# Parse a sample annotation
sample_annotation = os.path.join(base_path, 'Annotations', 'Missing_hole', '01_missing_hole_01.xml')
if os.path.exists(sample_annotation):
    tree = ET.parse(sample_annotation)
    root = tree.getroot()
    
    print(f"Sample annotation file: 01_missing_hole_01.xml")
    print(f"  - Filename: {root.find('filename').text}")
    print(f"  - Image size: {root.find('size/width').text} x {root.find('size/height').text} x {root.find('size/depth').text}")
    print(f"  - Number of objects: {len(root.findall('object'))}")
    
    print(f"\n  Objects in this image:")
    for i, obj in enumerate(root.findall('object'), 1):
        name = obj.find('name').text
        bndbox = obj.find('bndbox')
        xmin = bndbox.find('xmin').text
        ymin = bndbox.find('ymin').text
        xmax = bndbox.find('xmax').text
        ymax = bndbox.find('ymax').text
        width = int(xmax) - int(xmin)
        height = int(ymax) - int(ymin)
        print(f"    Object {i}: {name} - BBox: ({xmin},{ymin})-({xmax},{ymax}), Size: {width}x{height}px")

# Analyze objects per image
print("\n3. OBJECTS PER IMAGE ANALYSIS:")
print("-" * 80)

for category in categories:
    annotations_path = os.path.join(base_path, 'Annotations', category)
    if os.path.exists(annotations_path):
        # Sample first 10 annotations
        annotations = glob.glob(os.path.join(annotations_path, '*.xml'))[:10]
        object_counts = []
        
        for ann_path in annotations:
            tree = ET.parse(ann_path)
            root = tree.getroot()
            num_objects = len(root.findall('object'))
            object_counts.append(num_objects)
        
        if object_counts:
            print(f"{category:20s}: Avg {np.mean(object_counts):.1f} objects/image (sampled)")

# Analyze pixel intensity distribution
print("\n4. PIXEL INTENSITY ANALYSIS:")
print("-" * 80)

for category in categories[:2]:  # Sample first 2 categories to save time
    images_path = os.path.join(base_path, 'images', category)
    if os.path.exists(images_path):
        # Sample 1 image
        images = glob.glob(os.path.join(images_path, '*.jpg'))[:1]
        
        for img_path in images:
            img = cv2.imread(img_path)
            if img is not None:
                # Convert BGR to RGB
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                print(f"\n{category} - {os.path.basename(img_path)}:")
                print(f"  Red   channel: Mean={np.mean(img_rgb[:,:,0]):.2f}, Std={np.std(img_rgb[:,:,0]):.2f}")
                print(f"  Green channel: Mean={np.mean(img_rgb[:,:,1]):.2f}, Std={np.std(img_rgb[:,:,1]):.2f}")
                print(f"  Blue  channel: Mean={np.mean(img_rgb[:,:,2]):.2f}, Std={np.std(img_rgb[:,:,2]):.2f}")

print("\n" + "=" * 80)
print("KEY FINDINGS FOR YOUR PROJECT:")
print("=" * 80)
print("\n✓ DATASET SIZE CONSIDERATIONS (for RTX 3050 6GB VRAM):")
print("  - Total images: 693 (small dataset)")
print("  - Recommendation: Use data augmentation heavily")
print("  - Batch size: Start with 8-16 due to large image sizes")
print("  - Consider resizing images to 224x224 or 299x299")
print("\n✓ CLASS BALANCE:")
print("  - Nearly perfect balance (~16.6% per class)")
print("  - No need for weighted loss or oversampling")
print("\n✓ DATA STRUCTURE:")
print("  - This is primarily an OBJECT DETECTION dataset")
print("  - For classification task: Use the category folder as class label")
print("  - For detection task: Use bounding box annotations")
print("\n✓ CHALLENGES:")
print("  1. Small dataset size (693 images total)")
print("  2. High-resolution images (memory intensive)")
print("  3. Multiple defects can appear in single image")
print("  4. No 'normal/good' class - need to address this")
print("\n✓ RECOMMENDATIONS:")
print("  1. Use transfer learning (ResNet, EfficientNet, etc.)")
print("  2. Implement heavy data augmentation")
print("  3. Use K-fold cross-validation due to small dataset")
print("  4. Consider mixed precision training to save VRAM")
print("  5. Start with image size 224x224, gradually increase if possible")
print("  6. Consider creating a 'normal' class from non-defect regions")
print("=" * 80)
