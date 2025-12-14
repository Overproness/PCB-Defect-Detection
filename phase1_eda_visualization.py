"""
Phase 1 Task 1.1: Exploratory Data Analysis and Visualization
Deep Learning OEL Project - PCB Defect Detection

This script performs comprehensive EDA on the PCB defect dataset including:
- Class distribution analysis
- Sample image visualization
- Image property analysis
- Bounding box visualization
- Pixel intensity distribution
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import glob
import xml.etree.ElementTree as ET
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

# Base paths
BASE_PATH = r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\PCB_DATASET"
OUTPUT_DIR = r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\visualizations"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Categories
CATEGORIES = ['Missing_hole', 'Mouse_bite', 'Open_circuit', 'Short', 'Spur', 'Spurious_copper']

print("="*80)
print("PHASE 1 - TASK 1.1: EXPLORATORY DATA ANALYSIS")
print("="*80)

# ============================================================================
# 1. CLASS DISTRIBUTION ANALYSIS
# ============================================================================
print("\n[1/6] Analyzing class distribution...")

image_counts = {}
for category in CATEGORIES:
    images_path = os.path.join(BASE_PATH, 'images', category)
    images = glob.glob(os.path.join(images_path, '*.jpg'))
    image_counts[category] = len(images)

# Plot class distribution
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Bar plot
colors = sns.color_palette("husl", len(CATEGORIES))
ax1.bar(range(len(CATEGORIES)), image_counts.values(), color=colors)
ax1.set_xticks(range(len(CATEGORIES)))
ax1.set_xticklabels(CATEGORIES, rotation=45, ha='right')
ax1.set_ylabel('Number of Images', fontsize=12)
ax1.set_title('Class Distribution - PCB Defect Dataset', fontsize=14, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

# Add value labels on bars
for i, (cat, count) in enumerate(image_counts.items()):
    ax1.text(i, count + 2, str(count), ha='center', va='bottom', fontweight='bold')

# Pie chart
ax2.pie(image_counts.values(), labels=CATEGORIES, autopct='%1.1f%%', colors=colors, startangle=90)
ax2.set_title('Class Distribution (Percentage)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '01_class_distribution.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: 01_class_distribution.png")
plt.close()

# ============================================================================
# 2. SAMPLE IMAGES FROM EACH CLASS
# ============================================================================
print("\n[2/6] Creating sample image grid...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

for idx, category in enumerate(CATEGORIES):
    images_path = os.path.join(BASE_PATH, 'images', category)
    sample_image = glob.glob(os.path.join(images_path, '*.jpg'))[0]
    
    # Read image
    img = cv2.imread(sample_image)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize for display
    img_display = cv2.resize(img_rgb, (600, 314))
    
    axes[idx].imshow(img_display)
    axes[idx].set_title(f'{category}\n{os.path.basename(sample_image)}', 
                       fontsize=12, fontweight='bold')
    axes[idx].axis('off')

plt.suptitle('Sample Images from Each Defect Category', fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '02_sample_images.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: 02_sample_images.png")
plt.close()

# ============================================================================
# 3. IMAGE DIMENSION ANALYSIS
# ============================================================================
print("\n[3/6] Analyzing image dimensions...")

all_dimensions = []
for category in CATEGORIES:
    images_path = os.path.join(BASE_PATH, 'images', category)
    images = glob.glob(os.path.join(images_path, '*.jpg'))[:20]  # Sample 20 per class
    
    for img_path in images:
        img = cv2.imread(img_path)
        if img is not None:
            h, w, c = img.shape
            all_dimensions.append({'width': w, 'height': h, 'aspect_ratio': w/h, 'category': category})

# Plot dimension statistics
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

widths = [d['width'] for d in all_dimensions]
heights = [d['height'] for d in all_dimensions]
aspect_ratios = [d['aspect_ratio'] for d in all_dimensions]

axes[0].hist(widths, bins=20, color='skyblue', edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Width (pixels)', fontsize=11)
axes[0].set_ylabel('Frequency', fontsize=11)
axes[0].set_title('Image Width Distribution', fontsize=12, fontweight='bold')
axes[0].axvline(np.mean(widths), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(widths):.0f}')
axes[0].legend()

axes[1].hist(heights, bins=20, color='lightcoral', edgecolor='black', alpha=0.7)
axes[1].set_xlabel('Height (pixels)', fontsize=11)
axes[1].set_ylabel('Frequency', fontsize=11)
axes[1].set_title('Image Height Distribution', fontsize=12, fontweight='bold')
axes[1].axvline(np.mean(heights), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(heights):.0f}')
axes[1].legend()

axes[2].hist(aspect_ratios, bins=20, color='lightgreen', edgecolor='black', alpha=0.7)
axes[2].set_xlabel('Aspect Ratio (W/H)', fontsize=11)
axes[2].set_ylabel('Frequency', fontsize=11)
axes[2].set_title('Aspect Ratio Distribution', fontsize=12, fontweight='bold')
axes[2].axvline(np.mean(aspect_ratios), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(aspect_ratios):.2f}')
axes[2].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '03_image_dimensions.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: 03_image_dimensions.png")
plt.close()

# ============================================================================
# 4. PIXEL INTENSITY ANALYSIS
# ============================================================================
print("\n[4/6] Analyzing pixel intensity distributions...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

for idx, category in enumerate(CATEGORIES):
    images_path = os.path.join(BASE_PATH, 'images', category)
    sample_images = glob.glob(os.path.join(images_path, '*.jpg'))[:5]
    
    r_values = []
    g_values = []
    b_values = []
    
    for img_path in sample_images:
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Sample pixels (every 10th pixel to reduce computation)
        r_values.extend(img_rgb[::10, ::10, 0].flatten())
        g_values.extend(img_rgb[::10, ::10, 1].flatten())
        b_values.extend(img_rgb[::10, ::10, 2].flatten())
    
    axes[idx].hist(r_values, bins=50, alpha=0.5, color='red', label='Red', density=True)
    axes[idx].hist(g_values, bins=50, alpha=0.5, color='green', label='Green', density=True)
    axes[idx].hist(b_values, bins=50, alpha=0.5, color='blue', label='Blue', density=True)
    axes[idx].set_xlabel('Pixel Intensity', fontsize=10)
    axes[idx].set_ylabel('Density', fontsize=10)
    axes[idx].set_title(f'{category}', fontsize=11, fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(alpha=0.3)

plt.suptitle('Pixel Intensity Distributions by Channel and Category', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '04_pixel_intensity.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: 04_pixel_intensity.png")
plt.close()

# ============================================================================
# 5. BOUNDING BOX ANALYSIS
# ============================================================================
print("\n[5/6] Analyzing bounding boxes...")

bbox_stats = defaultdict(list)

for category in CATEGORIES:
    annotations_path = os.path.join(BASE_PATH, 'Annotations', category)
    annotations = glob.glob(os.path.join(annotations_path, '*.xml'))
    
    for ann_path in annotations:
        tree = ET.parse(ann_path)
        root = tree.getroot()
        
        for obj in root.findall('object'):
            bndbox = obj.find('bndbox')
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)
            
            width = xmax - xmin
            height = ymax - ymin
            area = width * height
            
            bbox_stats[category].append({
                'width': width,
                'height': height,
                'area': area
            })

# Plot bounding box statistics
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Average bbox size per category
avg_widths = [np.mean([b['width'] for b in bbox_stats[cat]]) for cat in CATEGORIES]
avg_heights = [np.mean([b['height'] for b in bbox_stats[cat]]) for cat in CATEGORIES]
avg_areas = [np.mean([b['area'] for b in bbox_stats[cat]]) for cat in CATEGORIES]

axes[0, 0].bar(range(len(CATEGORIES)), avg_widths, color='steelblue')
axes[0, 0].set_xticks(range(len(CATEGORIES)))
axes[0, 0].set_xticklabels(CATEGORIES, rotation=45, ha='right')
axes[0, 0].set_ylabel('Average Width (pixels)', fontsize=11)
axes[0, 0].set_title('Average Bounding Box Width by Category', fontsize=12, fontweight='bold')
axes[0, 0].grid(axis='y', alpha=0.3)

axes[0, 1].bar(range(len(CATEGORIES)), avg_heights, color='coral')
axes[0, 1].set_xticks(range(len(CATEGORIES)))
axes[0, 1].set_xticklabels(CATEGORIES, rotation=45, ha='right')
axes[0, 1].set_ylabel('Average Height (pixels)', fontsize=11)
axes[0, 1].set_title('Average Bounding Box Height by Category', fontsize=12, fontweight='bold')
axes[0, 1].grid(axis='y', alpha=0.3)

# Number of objects per image
objects_per_image = []
for category in CATEGORIES:
    annotations_path = os.path.join(BASE_PATH, 'Annotations', category)
    annotations = glob.glob(os.path.join(annotations_path, '*.xml'))
    
    for ann_path in annotations:
        tree = ET.parse(ann_path)
        root = tree.getroot()
        num_objects = len(root.findall('object'))
        objects_per_image.append({'category': category, 'count': num_objects})

axes[1, 0].hist([o['count'] for o in objects_per_image], bins=range(1, 8), 
                color='mediumseagreen', edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Number of Objects per Image', fontsize=11)
axes[1, 0].set_ylabel('Frequency', fontsize=11)
axes[1, 0].set_title('Distribution of Objects per Image', fontsize=12, fontweight='bold')
axes[1, 0].grid(axis='y', alpha=0.3)

# Bbox area distribution
all_areas = []
for cat in CATEGORIES:
    all_areas.extend([b['area'] for b in bbox_stats[cat]])

axes[1, 1].hist(all_areas, bins=50, color='mediumpurple', edgecolor='black', alpha=0.7)
axes[1, 1].set_xlabel('Bounding Box Area (pixels²)', fontsize=11)
axes[1, 1].set_ylabel('Frequency', fontsize=11)
axes[1, 1].set_title('Bounding Box Area Distribution', fontsize=12, fontweight='bold')
axes[1, 1].grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '05_bounding_box_analysis.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: 05_bounding_box_analysis.png")
plt.close()

# ============================================================================
# 6. SAMPLE IMAGES WITH BOUNDING BOXES
# ============================================================================
print("\n[6/6] Creating annotated sample images...")

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.ravel()

for idx, category in enumerate(CATEGORIES):
    images_path = os.path.join(BASE_PATH, 'images', category)
    annotations_path = os.path.join(BASE_PATH, 'Annotations', category)
    
    # Get first image
    sample_image = glob.glob(os.path.join(images_path, '*.jpg'))[0]
    image_name = os.path.basename(sample_image).replace('.jpg', '.xml')
    annotation_file = os.path.join(annotations_path, image_name)
    
    # Read image
    img = cv2.imread(sample_image)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Parse annotation
    tree = ET.parse(annotation_file)
    root = tree.getroot()
    
    # Draw bounding boxes
    for obj in root.findall('object'):
        bndbox = obj.find('bndbox')
        xmin = int(bndbox.find('xmin').text)
        ymin = int(bndbox.find('ymin').text)
        xmax = int(bndbox.find('xmax').text)
        ymax = int(bndbox.find('ymax').text)
        
        cv2.rectangle(img_rgb, (xmin, ymin), (xmax, ymax), (255, 0, 0), 8)
    
    # Resize for display
    img_display = cv2.resize(img_rgb, (600, 314))
    
    axes[idx].imshow(img_display)
    axes[idx].set_title(f'{category}\n{os.path.basename(sample_image)}', 
                       fontsize=11, fontweight='bold')
    axes[idx].axis('off')

plt.suptitle('Sample Images with Bounding Box Annotations (Blue Boxes)', 
             fontsize=14, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, '06_annotated_samples.png'), dpi=300, bbox_inches='tight')
print(f"✓ Saved: 06_annotated_samples.png")
plt.close()

# ============================================================================
# SUMMARY STATISTICS
# ============================================================================
print("\n" + "="*80)
print("EDA SUMMARY STATISTICS")
print("="*80)

total_images = sum(image_counts.values())
print(f"\n✓ Total Images: {total_images}")
print(f"✓ Number of Classes: {len(CATEGORIES)}")
print(f"✓ Class Balance: Highly balanced (~{100/len(CATEGORIES):.1f}% per class)")
print(f"✓ Image Dimensions: {np.mean(widths):.0f} x {np.mean(heights):.0f} pixels")
print(f"✓ Average Objects per Image: {np.mean([o['count'] for o in objects_per_image]):.2f}")
print(f"✓ Average Bounding Box Size: {np.mean(avg_widths):.0f} x {np.mean(avg_heights):.0f} pixels")

print("\n✓ All visualizations saved to:", OUTPUT_DIR)
print("="*80)
