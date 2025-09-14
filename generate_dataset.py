import os
import numpy as np
import cv2
from skimage import io, transform, exposure
from skimage.util import random_noise
from skimage.draw import disk, ellipse, polygon
import random
from tqdm import tqdm
import argparse

def create_synthetic_defects(base_image, defect_type, severity=1):
    """
    Apply synthetic defects to a base image
    """
    img = base_image.copy()
    h, w = img.shape[:2]
    
    # Adjust severity (1-3 scale)
    severity_factor = severity * 0.3
    
    if defect_type == "scratch":
        # Create scratch-like defects
        start_x = random.randint(0, w-1)
        start_y = random.randint(0, h-1)
        length = random.randint(20, 100) * severity
        angle = random.uniform(0, 2*np.pi)
        
        end_x = int(start_x + length * np.cos(angle))
        end_y = int(start_y + length * np.sin(angle))
        
        # Ensure points are within image bounds
        end_x = max(0, min(w-1, end_x))
        end_y = max(0, min(h-1, end_y))
        
        cv2.line(img, (start_x, start_y), (end_x, end_y), (0, 0, 0), thickness=severity)
    
    elif defect_type == "dent":
        # Create dent-like defects
        center_x = random.randint(0, w-1)
        center_y = random.randint(0, h-1)
        radius = random.randint(5, 30) * severity
        
        # Create a dark ellipse
        cv2.ellipse(img, (center_x, center_y), (radius, radius), 
                   0, 0, 360, (50, 50, 50), -1)
        cv2.ellipse(img, (center_x, center_y), (radius, radius), 
                   0, 0, 360, (0, 0, 0), severity)
    
    elif defect_type == "stain":
        # Create stain-like defects
        center_x = random.randint(0, w-1)
        center_y = random.randint(0, h-1)
        radius = random.randint(10, 40) * severity
        
        # Create irregular shape
        points = []
        for i in range(8):
            angle = 2 * np.pi * i / 8
            r_var = radius * random.uniform(0.7, 1.3)
            px = int(center_x + r_var * np.cos(angle))
            py = int(center_y + r_var * np.sin(angle))
            points.append([px, py])
        
        points = np.array([points], dtype=np.int32)
        cv2.fillPoly(img, points, (30, 30, 30))
    
    elif defect_type == "crack":
        # Create crack-like defects
        start_x = random.randint(0, w-1)
        start_y = random.randint(0, h-1)
        
        current_x, current_y = start_x, start_y
        for _ in range(5 * severity):
            angle = random.uniform(0, 2*np.pi)
            length = random.randint(5, 20)
            
            next_x = int(current_x + length * np.cos(angle))
            next_y = int(current_y + length * np.sin(angle))
            
            # Ensure points are within image bounds
            next_x = max(0, min(w-1, next_x))
            next_y = max(0, min(h-1, next_y))
            
            cv2.line(img, (current_x, current_y), (next_x, next_y), (0, 0, 0), thickness=severity)
            current_x, current_y = next_x, next_y
    
    elif defect_type == "discoloration":
        # Create discoloration
        center_x = random.randint(0, w-1)
        center_y = random.randint(0, h-1)
        radius = random.randint(20, 100) * severity
        
        # Create a mask for the affected area
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(mask, (center_x, center_y), radius, 255, -1)
        
        # Apply color shift to the masked area
        color_shift = np.array([random.randint(-50, 50), 
                               random.randint(-50, 50), 
                               random.randint(-50, 50)])
        
        img[mask > 0] = np.clip(img[mask > 0] + color_shift, 0, 255)
    
    return img

def generate_synthetic_dataset(output_dir, num_good=1000, num_defective=1000, image_size=128):
    """
    Generate a synthetic dataset for visual quality inspection
    """
    # Create output directories
    good_dir = os.path.join(output_dir, "good")
    defective_dir = os.path.join(output_dir, "defective")
    os.makedirs(good_dir, exist_ok=True)
    os.makedirs(defective_dir, exist_ok=True)
    
    # Define defect types
    defect_types = ["scratch", "dent", "stain", "crack", "discoloration"]
    
    print("Generating good samples...")
    # Generate good samples (textures without defects)
    for i in tqdm(range(num_good)):
        # Create a base texture
        texture_type = random.choice(["uniform", "gradient", "noise", "stripes"])
        
        if texture_type == "uniform":
            color = np.random.randint(150, 230, 3)
            img = np.full((image_size, image_size, 3), color, dtype=np.uint8)
        
        elif texture_type == "gradient":
            color1 = np.random.randint(150, 230, 3)
            color2 = np.random.randint(150, 230, 3)
            x = np.linspace(0, 1, image_size)
            y = np.linspace(0, 1, image_size)
            xx, yy = np.meshgrid(x, y)
            
            gradient = xx * 0.5 + yy * 0.5  # Diagonal gradient
            gradient = np.stack([gradient] * 3, axis=-1)
            img = (color1 * (1 - gradient) + color2 * gradient).astype(np.uint8)
        
        elif texture_type == "noise":
            base_color = np.random.randint(150, 230, 3)
            noise = np.random.normal(0, 25, (image_size, image_size, 3))
            img = np.clip(base_color + noise, 0, 255).astype(np.uint8)
        
        elif texture_type == "stripes":
            base_color = np.random.randint(150, 230, 3)
            stripe_color = base_color + np.random.randint(-30, 30, 3)
            img = np.full((image_size, image_size, 3), base_color, dtype=np.uint8)
            
            # Add stripes
            stripe_width = random.randint(5, 20)
            for j in range(0, image_size, stripe_width * 2):
                if random.random() > 0.5:  # Horizontal stripes
                    img[j:j+stripe_width, :] = stripe_color
                else:  # Vertical stripes
                    img[:, j:j+stripe_width] = stripe_color
        
        # Apply slight variations to make it more realistic
        if random.random() > 0.5:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        
        if random.random() > 0.7:
            img = random_noise(img, mode='gaussian', var=0.001)
            img = (img * 255).astype(np.uint8)
        
        # Save good sample
        cv2.imwrite(os.path.join(good_dir, f"good_{i:04d}.png"), img)
    
    print("Generating defective samples...")
    # Generate defective samples
    for i in tqdm(range(num_defective)):
        # Load a random good sample as base
        good_sample_idx = random.randint(0, num_good-1)
        base_img = cv2.imread(os.path.join(good_dir, f"good_{good_sample_idx:04d}.png"))
        
        # Apply one or more defects
        num_defects = random.randint(1, 3)
        for _ in range(num_defects):
            defect_type = random.choice(defect_types)
            severity = random.randint(1, 3)
            base_img = create_synthetic_defects(base_img, defect_type, severity)
        
        # Save defective sample
        cv2.imwrite(os.path.join(defective_dir, f"defective_{i:04d}.png"), base_img)
    
    print(f"Dataset generated successfully!")
    print(f"Good samples: {num_good}")
    print(f"Defective samples: {num_defective}")
    print(f"Saved to: {output_dir}")

def download_and_prepare_real_dataset(dataset_name, output_dir):
    """
    Prepare real-world datasets for visual quality inspection
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if dataset_name == "mvtec":
        print("Please download the MVTec AD dataset from: https://www.mvtec.com/company/research/datasets/mvtec-ad")
        print("Then extract it and organize according to the expected structure.")
        
    elif dataset_name == "dags":
        print("Please download the DAGM 2007 dataset from: https://hci.iwr.uni-heidelberg.de/node/3616")
        print("Then extract it and organize according to the expected structure.")
        
    elif dataset_name == "kolektor":
        print("Please download the KolektorSDD dataset from: https://www.vicos.si/Downloads/KolektorSDD")
        print("Then extract it and organize according to the expected structure.")
    
    else:
        print(f"Unknown dataset: {dataset_name}")
        print("Available options: mvtec, dags, kolektor")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic dataset for visual quality inspection")
    parser.add_argument("--output_dir", type=str, default="./sample_data", help="Output directory for the dataset")
    parser.add_argument("--num_good", type=int, default=500, help="Number of good samples to generate")
    parser.add_argument("--num_defective", type=int, default=500, help="Number of defective samples to generate")
    parser.add_argument("--image_size", type=int, default=128, help="Size of the generated images")
    parser.add_argument("--real_dataset", type=str, help="Prepare a real dataset: mvtec, dags, or kolektor")
    
    args = parser.parse_args()
    
    if args.real_dataset:
        download_and_prepare_real_dataset(args.real_dataset, args.output_dir)
    else:
        generate_synthetic_dataset(args.output_dir, args.num_good, args.num_defective, args.image_size)