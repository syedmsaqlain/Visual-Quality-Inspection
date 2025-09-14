import os
from collections import Counter

def analyze_dataset(dataset_path):
    splits = ['train', 'val', 'test']
    classes = ['good', 'defective']
    
    for split in splits:
        print(f"\n{split.upper()} SET:")
        for cls in classes:
            cls_path = os.path.join(dataset_path, split, cls)
            if os.path.exists(cls_path):
                num_images = len([f for f in os.listdir(cls_path) 
                                if f.endswith(('.png', '.jpg', '.jpeg'))])
                print(f"  {cls}: {num_images} images")
        
        # Calculate class distribution
        total = 0
        counts = {}
        for cls in classes:
            cls_path = os.path.join(dataset_path, split, cls)
            if os.path.exists(cls_path):
                num_images = len([f for f in os.listdir(cls_path) 
                                if f.endswith(('.png', '.jpg', '.jpeg'))])
                counts[cls] = num_images
                total += num_images
        
        if total > 0:
            print(f"  Class distribution:")
            for cls, count in counts.items():
                percentage = (count / total) * 100
                print(f"    {cls}: {count} ({percentage:.1f}%)")

# Analyze your dataset
analyze_dataset('./organized_data')