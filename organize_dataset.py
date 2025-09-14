import os
import shutil
import splitfolders

def organize_dataset(dataset_path, output_path, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Organize the dataset into train, validation, and test sets
    """
    # Create the directory structure
    splits = ['train', 'val', 'test']
    classes = ['good', 'defective']
    
    for split in splits:
        for cls in classes:
            os.makedirs(os.path.join(output_path, split, cls), exist_ok=True)
    
    # Use splitfolders to split the dataset
    splitfolders.ratio(
        dataset_path, 
        output=output_path,
        seed=42,
        ratio=(train_ratio, val_ratio, test_ratio),
        group_prefix=None,
        move=False
    )
    
    print(f"Dataset organized successfully!")
    print(f"Training set: {train_ratio*100}%")
    print(f"Validation set: {val_ratio*100}%")
    print(f"Test set: {test_ratio*100}%")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Organize dataset into train, val, test splits")
    parser.add_argument("--dataset_path", type=str, default="./sample_data", help="Path to the dataset")
    parser.add_argument("--output_path", type=str, default="./organized_data", help="Output path for organized dataset")
    parser.add_argument("--train_ratio", type=float, default=0.7, help="Ratio of training data")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Ratio of validation data")
    parser.add_argument("--test_ratio", type=float, default=0.15, help="Ratio of test data")
    
    args = parser.parse_args()
    
    organize_dataset(args.dataset_path, args.output_path, args.train_ratio, args.val_ratio, args.test_ratio)