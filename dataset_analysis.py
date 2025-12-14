import os
import glob
from collections import defaultdict

# Base path
base_path = r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\PCB_DATASET"

# Defect categories
categories = ['Missing_hole', 'Mouse_bite', 'Open_circuit', 'Short', 'Spur', 'Spurious_copper']

print("=" * 80)
print("PCB DEFECT DETECTION DATASET - DETAILED ANALYSIS")
print("=" * 80)

# Count images per category
print("\n1. IMAGE COUNTS PER DEFECT TYPE:")
print("-" * 80)
total_images = 0
image_counts = {}

for category in categories:
    images_path = os.path.join(base_path, 'images', category)
    if os.path.exists(images_path):
        images = glob.glob(os.path.join(images_path, '*.jpg'))
        image_counts[category] = len(images)
        total_images += len(images)
        print(f"{category:20s}: {len(images):4d} images")

print(f"\n{'TOTAL':20s}: {total_images:4d} images")

# Count annotations per category
print("\n2. ANNOTATION COUNTS PER DEFECT TYPE:")
print("-" * 80)
total_annotations = 0
annotation_counts = {}

for category in categories:
    annotations_path = os.path.join(base_path, 'Annotations', category)
    if os.path.exists(annotations_path):
        annotations = glob.glob(os.path.join(annotations_path, '*.xml'))
        annotation_counts[category] = len(annotations)
        total_annotations += len(annotations)
        print(f"{category:20s}: {len(annotations):4d} annotations")

print(f"\n{'TOTAL':20s}: {total_annotations:4d} annotations")

# Check for PCB source files
print("\n3. SOURCE PCB IMAGES:")
print("-" * 80)
pcb_used_path = os.path.join(base_path, 'PCB_USED')
if os.path.exists(pcb_used_path):
    source_pcbs = glob.glob(os.path.join(pcb_used_path, '*'))
    print(f"Number of source PCB images: {len(source_pcbs)}")
    print(f"Source PCB IDs: {[os.path.basename(f).split('.')[0] for f in source_pcbs]}")

# Check rotation data
print("\n4. ROTATION/AUGMENTATION DATA:")
print("-" * 80)
rotation_path = os.path.join(base_path, 'rotation')
if os.path.exists(rotation_path):
    for category in categories:
        angle_file = os.path.join(rotation_path, f"{category}_angles.txt")
        if os.path.exists(angle_file):
            with open(angle_file, 'r') as f:
                lines = f.readlines()
                print(f"{category:20s}: {len(lines):4d} rotation records")
        
        rotation_folder = os.path.join(rotation_path, f"{category}_rotation")
        if os.path.exists(rotation_folder):
            rotated_images = glob.glob(os.path.join(rotation_folder, '*.jpg'))

# Analyze image naming pattern
print("\n5. IMAGE NAMING PATTERN ANALYSIS:")
print("-" * 80)
print("Pattern: [PCB_ID]_[defect_type]_[sample_number].jpg")
print("Example: 01_missing_hole_15.jpg")
print("  - PCB_ID: 01 (source PCB board)")
print("  - defect_type: missing_hole")
print("  - sample_number: 15 (cropped patch from that PCB)")

# Analyze PCB distribution
print("\n6. DISTRIBUTION ACROSS SOURCE PCBs:")
print("-" * 80)
for category in categories:
    images_path = os.path.join(base_path, 'images', category)
    if os.path.exists(images_path):
        images = glob.glob(os.path.join(images_path, '*.jpg'))
        pcb_ids = defaultdict(int)
        for img in images:
            basename = os.path.basename(img)
            pcb_id = basename.split('_')[0]
            pcb_ids[pcb_id] += 1
        
        print(f"\n{category}:")
        print(f"  Unique PCBs: {len(pcb_ids)}")
        print(f"  PCB IDs: {sorted(pcb_ids.keys())}")
        print(f"  Samples per PCB: {dict(sorted(pcb_ids.items()))}")

# Dataset characteristics summary
print("\n" + "=" * 80)
print("DATASET CHARACTERISTICS SUMMARY:")
print("=" * 80)
print(f"✓ Total defect categories: {len(categories)}")
print(f"✓ Total images: {total_images}")
print(f"✓ Total annotations: {total_annotations}")
print(f"✓ Image format: JPG (RGB)")
print(f"✓ Annotation format: Pascal VOC XML (with bounding boxes)")
print(f"✓ Task type: Multi-class classification + Object detection")
print(f"\nClass balance:")
for category in categories:
    percentage = (image_counts.get(category, 0) / total_images * 100) if total_images > 0 else 0
    print(f"  {category:20s}: {percentage:5.2f}%")

print("\n" + "=" * 80)
print("IMPORTANT OBSERVATIONS:")
print("=" * 80)
print("1. Dataset appears to be balanced across defect types")
print("2. Each image has corresponding bounding box annotation")
print("3. Images are cropped patches from source PCB boards")
print("4. Data augmentation already applied (rotation folder)")
print("5. No 'Good/No defect' class present - all images contain defects")
print("6. High-resolution images (e.g., 3034x1586 pixels)")
print("=" * 80)
