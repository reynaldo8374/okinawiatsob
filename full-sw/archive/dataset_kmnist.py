"""
Kuzushiji-MNIST Dataset Loader for Hiragana Vowels
Filters only the 5 vowel classes: あ い う え お

Dataset: Kuzushiji-MNIST (70,000 images, 28x28)
Classes to extract:
- Class 0 (お) → Label 0
- Class 1 (き) → Skip
- Class 2 (す) → Skip  
- Class 3 (つ) → Skip
- Class 4 (な) → Skip
- Class 5 (は) → Skip
- Class 6 (ま) → Skip
- Class 7 (や) → Skip
- Class 8 (れ) → Skip
- Class 9 (を) → Skip

Note: KMNIST contains 10 hiragana but not all vowels.
We'll need to use Kuzushiji-49 dataset instead for full vowel coverage.

For now, this is a template. User needs to download proper hiragana vowel dataset.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from PIL import Image
import os

class HiraganaVowelDataset(Dataset):
    """
    Dataset for Hiragana Vowels (あ い う え お)
    Resizes 28x28 images to 16x16 for FPGA optimization
    """
    
    # Vowel mapping (placeholder - needs actual dataset)
    VOWELS = {
        'a': 0,  # あ
        'i': 1,  # い
        'u': 2,  # う
        'e': 3,  # え
        'o': 4   # お
    }
    
    VOWEL_NAMES = ['あ', 'い', 'う', 'え', 'お']
    
    def __init__(self, data_dir, img_size=16, transform=None):
        """
        Args:
            data_dir: Path to dataset directory
            img_size: Target image size (default: 16)
            transform: Optional transforms
        """
        self.data_dir = data_dir
        self.img_size = img_size
        
        # Default transform: resize to 16x16, convert to tensor, normalize
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5])  # Normalize to [-1, 1]
            ])
        else:
            self.transform = transform
            
        # Load data (placeholder - implement based on actual dataset structure)
        self.images = []
        self.labels = []
        
        self._load_data()
        
    def _load_data(self):
        """
        Load hiragana vowel images from directory
        Expected structure:
        data_dir/
            a/  (あ)
                img1.png
                img2.png
                ...
            i/  (い)
            u/  (う)
            e/  (え)
            o/  (お)
        """
        if not os.path.exists(self.data_dir):
            print(f"⚠️  Dataset directory not found: {self.data_dir}")
            print(f"📥 Please download Kuzushiji-49 or ETL dataset and organize as:")
            print(f"   {self.data_dir}/")
            print(f"      a/ (あ) - images for vowel A")
            print(f"      i/ (い) - images for vowel I")
            print(f"      u/ (う) - images for vowel U")
            print(f"      e/ (え) - images for vowel E")
            print(f"      o/ (お) - images for vowel O")
            return
        
        vowel_dirs = ['a', 'i', 'u', 'e', 'o']
        
        for vowel in vowel_dirs:
            vowel_path = os.path.join(self.data_dir, vowel)
            if not os.path.exists(vowel_path):
                print(f"⚠️  Missing directory for vowel '{vowel}': {vowel_path}")
                continue
                
            label = self.VOWELS[vowel]
            
            # Load all images in this vowel directory
            image_files = [f for f in os.listdir(vowel_path) 
                          if f.endswith(('.png', '.jpg', '.jpeg'))]
            
            for img_file in image_files:
                img_path = os.path.join(vowel_path, img_file)
                self.images.append(img_path)
                self.labels.append(label)
        
        print(f"✅ Loaded {len(self.images)} images")
        for i, vowel_name in enumerate(self.VOWEL_NAMES):
            count = self.labels.count(i)
            print(f"   {vowel_name}: {count} images")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.images[idx]
        image = Image.open(img_path).convert('L')  # Convert to grayscale
        
        # Apply transform
        if self.transform:
            image = self.transform(image)
        
        # Get label
        label = self.labels[idx]
        
        return image, label
    
    def get_sample_images(self, num_samples=5):
        """Get one sample image per vowel class"""
        samples = []
        for vowel_idx in range(5):
            # Find first occurrence of this vowel
            try:
                idx = self.labels.index(vowel_idx)
                image, label = self[idx]
                samples.append((image, label, self.VOWEL_NAMES[label]))
            except ValueError:
                print(f"⚠️  No samples found for {self.VOWEL_NAMES[vowel_idx]}")
        return samples

def create_dataloaders(data_dir, batch_size=128, img_size=16, num_workers=4):
    """
    Create train and test dataloaders
    
    Args:
        data_dir: Path to dataset (should have train/ and test/ subdirs)
        batch_size: Batch size
        img_size: Image size (default: 16)
        num_workers: Number of worker processes
    
    Returns:
        train_loader, test_loader
    """
    train_dir = os.path.join(data_dir, 'train')
    test_dir = os.path.join(data_dir, 'test')
    
    train_dataset = HiraganaVowelDataset(train_dir, img_size=img_size)
    test_dataset = HiraganaVowelDataset(test_dir, img_size=img_size)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, test_loader

if __name__ == "__main__":
    # Test dataset loader
    print("Testing Hiragana Vowel Dataset Loader")
    print("=" * 60)
    
    # Try to load dataset
    data_dir = "../dataset/hiragana_vowels/train"
    
    try:
        dataset = HiraganaVowelDataset(data_dir, img_size=16)
        
        if len(dataset) > 0:
            print(f"\n✅ Dataset loaded successfully!")
            print(f"Total images: {len(dataset)}")
            
            # Test loading one sample
            image, label = dataset[0]
            print(f"\nSample image shape: {image.shape}")
            print(f"Sample label: {label} ({dataset.VOWEL_NAMES[label]})")
            print(f"Value range: [{image.min():.2f}, {image.max():.2f}]")
        else:
            print("\n⚠️  Dataset is empty!")
            
    except Exception as e:
        print(f"\n❌ Error loading dataset: {e}")
        print("\n📥 Dataset Setup Instructions:")
        print("=" * 60)
        print("1. Download Kuzushiji-49 dataset or ETL Character Database")
        print("2. Extract hiragana vowels: あ い う え お")
        print("3. Organize in folders:")
        print("   dataset/hiragana_vowels/")
        print("       train/")
        print("           a/  (あ images)")
        print("           i/  (い images)")
        print("           u/  (う images)")
        print("           e/  (え images)")
        print("           o/  (お images)")
        print("       test/")
        print("           (same structure)")
        print("\n4. Aim for ~6,000 images per vowel (30K total)")
        print("=" * 60)
