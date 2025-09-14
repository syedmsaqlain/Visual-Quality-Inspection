import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

class QualityInspectionDataset(Dataset):
    def __init__(self, root_dir, mode='train', transform=None, use_only_good=False):
        """
        Dataset for visual quality inspection
        
        Args:
            root_dir (str): Root directory of the dataset
            mode (str): One of 'train', 'val', or 'test'
            transform: Transformations to apply to images
            use_only_good (bool): If True, only use good samples (for autoencoder training)
        """
        self.root_dir = root_dir
        self.mode = mode
        self.transform = transform
        self.use_only_good = use_only_good
        
        # Set up paths
        self.good_path = os.path.join(root_dir, mode, 'good')
        self.defective_path = os.path.join(root_dir, mode, 'defective')
        
        # Get image paths
        self.image_paths = []
        self.labels = []
        
        # Add good samples
        if os.path.exists(self.good_path):
            for img_name in os.listdir(self.good_path):
                if img_name.endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(self.good_path, img_name))
                    self.labels.append(0)  # 0 for good
        
        # Add defective samples if not using only good samples
        if not use_only_good and os.path.exists(self.defective_path):
            for img_name in os.listdir(self.defective_path):
                if img_name.endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(self.defective_path, img_name))
                    self.labels.append(1)  # 1 for defective
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_data_loaders(data_dir, batch_size=32, img_size=128, use_only_good=False):
    """
    Create data loaders for training, validation, and testing
    
    Args:
        data_dir (str): Root directory of the organized dataset
        batch_size (int): Batch size for data loaders
        img_size (int): Size to resize images to
        use_only_good (bool): If True, only use good samples (for autoencoder training)
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    # Define transformations
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = QualityInspectionDataset(
        root_dir=data_dir,
        mode='train',
        transform=train_transform,
        use_only_good=use_only_good
    )
    
    val_dataset = QualityInspectionDataset(
        root_dir=data_dir,
        mode='val',
        transform=val_transform,
        use_only_good=use_only_good
    )
    
    test_dataset = QualityInspectionDataset(
        root_dir=data_dir,
        mode='test',
        transform=val_transform,
        use_only_good=use_only_good
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=2
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=2
    )
    
    return train_loader, val_loader, test_loader

# Example usage
if __name__ == "__main__":
    # Generate synthetic dataset
    from generate_dataset import generate_synthetic_dataset
    from organize_dataset import organize_dataset
    
    # Generate dataset
    generate_synthetic_dataset("./raw_data", num_good=100, num_defective=100)
    
    # Organize dataset
    organize_dataset("./raw_data", "./organized_data")
    
    # Create data loaders
    train_loader, val_loader, test_loader = get_data_loaders("./organized_data")
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")