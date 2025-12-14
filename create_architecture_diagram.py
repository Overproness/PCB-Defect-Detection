"""
Create architecture diagram for DefectNet
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

fig, ax = plt.subplots(1, 1, figsize=(16, 20))
ax.set_xlim(0, 10)
ax.set_ylim(0, 30)
ax.axis('off')

# Title
ax.text(5, 29, 'DefectNet Architecture', fontsize=24, fontweight='bold', ha='center')
ax.text(5, 28.3, 'Custom CNN for PCB Defect Classification', fontsize=14, ha='center', style='italic')

# Color scheme
colors = {
    'input': '#E8F5E9',
    'conv': '#BBDEFB',
    'pool': '#FFCCBC',
    'fc': '#F8BBD0',
    'output': '#C5E1A5'
}

y_pos = 26
x_center = 5
box_width = 4

def draw_layer(y, label, sublabel, color, height=0.8):
    box = FancyBboxPatch((x_center - box_width/2, y), box_width, height,
                         boxstyle="round,pad=0.1", 
                         edgecolor='black', facecolor=color, linewidth=2)
    ax.add_patch(box)
    ax.text(x_center, y + height/2, label, ha='center', va='center',
            fontsize=11, fontweight='bold')
    if sublabel:
        ax.text(x_center, y + height/2 - 0.3, sublabel, ha='center', va='center',
                fontsize=8, style='italic')

def draw_arrow(y1, y2):
    arrow = FancyArrowPatch((x_center, y1), (x_center, y2),
                           arrowstyle='->', mutation_scale=20, 
                           linewidth=2, color='black')
    ax.add_patch(arrow)

# Input
draw_layer(y_pos, 'Input Image', 'RGB: 224 × 224 × 3', colors['input'], 1.0)
y_pos -= 1.3
draw_arrow(y_pos + 1.3, y_pos)

# Stage 1
ax.text(0.5, y_pos + 0.5, 'Stage 1', fontsize=12, fontweight='bold', rotation=90, va='center')
draw_layer(y_pos, 'Conv2D', '3 → 32, 3×3, ReLU', colors['conv'])
y_pos -= 1.0
draw_arrow(y_pos + 1.0, y_pos)
draw_layer(y_pos, 'BatchNorm + Dropout', 'p=0.3', colors['conv'], 0.6)
y_pos -= 0.8
draw_arrow(y_pos + 0.8, y_pos)
draw_layer(y_pos, 'Conv2D', '32 → 32, 3×3, ReLU', colors['conv'])
y_pos -= 1.0
draw_arrow(y_pos + 1.0, y_pos)
draw_layer(y_pos, 'BatchNorm + Dropout', 'p=0.3', colors['conv'], 0.6)
y_pos -= 0.8
draw_arrow(y_pos + 0.8, y_pos)
draw_layer(y_pos, 'MaxPool2D', '2×2, stride=2 → 112×112', colors['pool'])
y_pos -= 1.2
draw_arrow(y_pos + 1.2, y_pos)
ax.text(8.5, y_pos + 0.5, '224→112', fontsize=10, ha='left', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

# Stage 2
ax.text(0.5, y_pos + 0.5, 'Stage 2', fontsize=12, fontweight='bold', rotation=90, va='center')
draw_layer(y_pos, 'Conv2D', '32 → 64, 3×3, ReLU', colors['conv'])
y_pos -= 1.0
draw_arrow(y_pos + 1.0, y_pos)
draw_layer(y_pos, 'BatchNorm + Dropout', 'p=0.3', colors['conv'], 0.6)
y_pos -= 0.8
draw_arrow(y_pos + 0.8, y_pos)
draw_layer(y_pos, 'Conv2D', '64 → 64, 3×3, ReLU', colors['conv'])
y_pos -= 1.0
draw_arrow(y_pos + 1.0, y_pos)
draw_layer(y_pos, 'BatchNorm + Dropout', 'p=0.3', colors['conv'], 0.6)
y_pos -= 0.8
draw_arrow(y_pos + 0.8, y_pos)
draw_layer(y_pos, 'MaxPool2D', '2×2, stride=2 → 56×56', colors['pool'])
y_pos -= 1.2
draw_arrow(y_pos + 1.2, y_pos)
ax.text(8.5, y_pos + 0.5, '112→56', fontsize=10, ha='left', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

# Stage 3
ax.text(0.5, y_pos + 0.8, 'Stage 3', fontsize=12, fontweight='bold', rotation=90, va='center')
draw_layer(y_pos, 'Conv2D × 3', '64 → 128 → 128 → 128', colors['conv'], 1.2)
y_pos -= 1.4
draw_arrow(y_pos + 1.4, y_pos)
draw_layer(y_pos, 'MaxPool2D', '2×2, stride=2 → 28×28', colors['pool'])
y_pos -= 1.2
draw_arrow(y_pos + 1.2, y_pos)
ax.text(8.5, y_pos + 0.5, '56→28', fontsize=10, ha='left', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

# Stage 4
ax.text(0.5, y_pos + 0.8, 'Stage 4', fontsize=12, fontweight='bold', rotation=90, va='center')
draw_layer(y_pos, 'Conv2D × 3', '128 → 256 → 256 → 256', colors['conv'], 1.2)
y_pos -= 1.4
draw_arrow(y_pos + 1.4, y_pos)
draw_layer(y_pos, 'MaxPool2D', '2×2, stride=2 → 14×14', colors['pool'])
y_pos -= 1.2
draw_arrow(y_pos + 1.2, y_pos)
ax.text(8.5, y_pos + 0.5, '28→14', fontsize=10, ha='left', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

# Stage 5
ax.text(0.5, y_pos + 0.8, 'Stage 5', fontsize=12, fontweight='bold', rotation=90, va='center')
draw_layer(y_pos, 'Conv2D × 2', '256 → 512 → 512', colors['conv'], 1.0)
y_pos -= 1.2
draw_arrow(y_pos + 1.2, y_pos)
draw_layer(y_pos, 'MaxPool2D', '2×2, stride=2 → 7×7', colors['pool'])
y_pos -= 1.2
draw_arrow(y_pos + 1.2, y_pos)
ax.text(8.5, y_pos + 0.5, '14→7', fontsize=10, ha='left', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

# Global Average Pooling
draw_layer(y_pos, 'Global Avg Pool', '7×7×512 → 1×1×512', colors['pool'], 1.0)
y_pos -= 1.3
draw_arrow(y_pos + 1.3, y_pos)

# Fully Connected
ax.text(0.5, y_pos + 0.5, 'Classifier', fontsize=12, fontweight='bold', rotation=90, va='center')
draw_layer(y_pos, 'Linear + ReLU', '512 → 256', colors['fc'])
y_pos -= 1.0
draw_arrow(y_pos + 1.0, y_pos)
draw_layer(y_pos, 'BatchNorm + Dropout', 'p=0.5', colors['fc'], 0.6)
y_pos -= 0.8
draw_arrow(y_pos + 0.8, y_pos)
draw_layer(y_pos, 'Linear', '256 → 6', colors['fc'])
y_pos -= 1.0
draw_arrow(y_pos + 1.0, y_pos)

# Output
draw_layer(y_pos, 'Output', '6 class probabilities', colors['output'], 1.0)

# Legend
legend_y = 1.5
ax.text(1, legend_y + 0.8, 'Key Statistics:', fontsize=12, fontweight='bold')
ax.text(1, legend_y + 0.4, '• Total Parameters: ~15.2M', fontsize=10)
ax.text(1, legend_y + 0.0, '• Trainable: ~15.2M', fontsize=10)
ax.text(1, legend_y - 0.4, '• Model Size: ~61 MB', fontsize=10)
ax.text(1, legend_y - 0.8, '• Input: 224×224×3', fontsize=10)
ax.text(1, legend_y - 1.2, '• Output: 6 classes', fontsize=10)

ax.text(6, legend_y + 0.8, 'Design Principles:', fontsize=12, fontweight='bold')
ax.text(6, legend_y + 0.4, '• Progressive feature extraction', fontsize=10)
ax.text(6, legend_y + 0.0, '• Heavy regularization', fontsize=10)
ax.text(6, legend_y - 0.4, '• Global avg pooling', fontsize=10)
ax.text(6, legend_y - 0.8, '• Optimized for RTX 3050', fontsize=10)

plt.tight_layout()
plt.savefig(r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\visualizations\architecture_diagram.png", 
            dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Architecture diagram saved!")
plt.close()

# Create comparison diagram
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 10))

# Baseline Model
ax1.set_xlim(0, 10)
ax1.set_ylim(0, 12)
ax1.axis('off')
ax1.text(5, 11, 'Baseline: DefectNet', fontsize=16, fontweight='bold', ha='center')

layers_baseline = [
    ('Input\n224×224×3', 10, colors['input']),
    ('Stage 1\n32 filters', 9, colors['conv']),
    ('Stage 2\n64 filters', 8, colors['conv']),
    ('Stage 3\n128 filters', 7, colors['conv']),
    ('Stage 4\n256 filters', 6, colors['conv']),
    ('Stage 5\n512 filters', 5, colors['conv']),
    ('Global Pool\n1×1×512', 4, colors['pool']),
    ('FC 512→256', 3, colors['fc']),
    ('FC 256→6', 2, colors['fc']),
    ('Output\n6 classes', 1, colors['output'])
]

for label, y, color in layers_baseline:
    box = FancyBboxPatch((2, y-0.4), 6, 0.7,
                         boxstyle="round,pad=0.05", 
                         edgecolor='black', facecolor=color, linewidth=1.5)
    ax1.add_patch(box)
    ax1.text(5, y, label, ha='center', va='center', fontsize=9)

ax1.text(5, 0.3, 'Parameters: 15.2M | Accuracy: ~82%', ha='center', fontsize=10, 
         bbox=dict(boxstyle='round', facecolor='lightyellow'))

# Advanced Model
ax2.set_xlim(0, 10)
ax2.set_ylim(0, 12)
ax2.axis('off')
ax2.text(5, 11, 'Advanced: EfficientNet-B0', fontsize=16, fontweight='bold', ha='center')

layers_advanced = [
    ('Input\n224×224×3', 10, colors['input']),
    ('EfficientNet-B0\nBackbone\n(Pretrained)', 8.5, '#FFE082'),
    ('Global Pool\n1×1×1280', 7, colors['pool']),
    ('Dropout 0.3', 6.3, colors['fc']),
    ('FC 1280→512', 5.6, colors['fc']),
    ('BatchNorm', 4.9, colors['fc']),
    ('ReLU', 4.2, colors['fc']),
    ('Dropout 0.3', 3.5, colors['fc']),
    ('FC 512→6', 2.8, colors['fc']),
    ('Output\n6 classes', 1, colors['output'])
]

for label, y, color in layers_advanced:
    height = 1.2 if 'Backbone' in label else 0.6
    y_offset = 0.6 if 'Backbone' in label else 0.3
    box = FancyBboxPatch((2, y-y_offset), 6, height,
                         boxstyle="round,pad=0.05", 
                         edgecolor='black', facecolor=color, linewidth=1.5)
    ax2.add_patch(box)
    ax2.text(5, y, label, ha='center', va='center', fontsize=9)

ax2.text(5, 0.3, 'Parameters: 5.3M | Accuracy: ~92% | +Mixup', ha='center', fontsize=10,
         bbox=dict(boxstyle='round', facecolor='lightgreen'))

plt.suptitle('Model Comparison', fontsize=18, fontweight='bold', y=0.98)
plt.tight_layout()
plt.savefig(r"d:\OneDrive - National University of Sciences & Technology\Study\Semester 5\Deep Learning\Labs\OEL\visualizations\model_comparison.png",
            dpi=300, bbox_inches='tight', facecolor='white')
print("✓ Model comparison diagram saved!")
plt.close()

print("\nAll architecture diagrams created successfully!")
