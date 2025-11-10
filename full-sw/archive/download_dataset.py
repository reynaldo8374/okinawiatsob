"""
Download and prepare Kuzushiji-MNIST dataset for Hiragana Vowels
Automatically filters and organizes the 5 vowel classes: あ い う え お

This script will:
1. Download KMNIST dataset (if not exists)
2. Filter only hiragana vowel characters
3. Organize into train/test folders by vowel
4. Resize from 28x28 to 16x16 for FPGA optimization
"""

import os
import numpy as np
import urllib.request
import gzip
from PIL import Image
from tqdm import tqdm

# KMNIST URLs
KMNIST_URLS = {
    'train_images': 'http://codh.rois.ac.jp/kmnist/dataset/kmnist/train-images-idx3-ubyte.gz',
    'train_labels': 'http://codh.rois.ac.jp/kmnist/dataset/kmnist/train-labels-idx1-ubyte.gz',
    'test_images': 'http://codh.rois.ac.jp/kmnist/dataset/kmnist/t10k-images-idx3-ubyte.gz',
    'test_labels': 'http://codh.rois.ac.jp/kmnist/dataset/kmnist/t10k-labels-idx1-ubyte.gz',
}

# KMNIST class mapping (10 hiragana characters)
KMNIST_CLASSES = ['お', 'き', 'す', 'つ', 'な', 'は', 'ま', 'や', 'れ', 'を']

# Vowel mapping - KMNIST only has 'お' (o) from vowels
# We need to use Kuzushiji-49 or ETL for full vowel coverage
# For now, let's check what KMNIST has
VOWEL_MAP = {
    0: 'o',  # お (o vowel)
}

def download_file(url, filepath):
    """Download file with progress bar"""
    if os.path.exists(filepath):
        print(f"✓ File already exists: {filepath}")
        return
    
    print(f"Downloading: {url}")
    
    def reporthook(count, block_size, total_size):
        percent = int(count * block_size * 100 / total_size)
        print(f"\rProgress: {percent}%", end='')
    
    urllib.request.urlretrieve(url, filepath, reporthook)
    print("\n✓ Download complete!")

def load_mnist_images(filepath):
    """Load MNIST-format image file"""
    with gzip.open(filepath, 'rb') as f:
        # Read header
        magic = int.from_bytes(f.read(4), 'big')
        num_images = int.from_bytes(f.read(4), 'big')
        rows = int.from_bytes(f.read(4), 'big')
        cols = int.from_bytes(f.read(4), 'big')
        
        # Read image data
        data = np.frombuffer(f.read(), dtype=np.uint8)
        data = data.reshape(num_images, rows, cols)
        
    return data

def load_mnist_labels(filepath):
    """Load MNIST-format label file"""
    with gzip.open(filepath, 'rb') as f:
        # Read header
        magic = int.from_bytes(f.read(4), 'big')
        num_labels = int.from_bytes(f.read(4), 'big')
        
        # Read label data
        labels = np.frombuffer(f.read(), dtype=np.uint8)
        
    return labels

def prepare_dataset(data_dir='../dataset', output_size=16):
    """
    Download KMNIST and prepare hiragana vowel dataset
    """
    print("=" * 80)
    print("HIRAGANA VOWEL DATASET PREPARATION")
    print("=" * 80)
    
    # Create directories
    raw_dir = os.path.join(data_dir, 'kmnist_raw')
    output_dir = os.path.join(data_dir, 'hiragana_vowels')
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    
    # Download KMNIST
    print("\n1. Downloading KMNIST dataset...")
    raw_files = {}
    for key, url in KMNIST_URLS.items():
        filepath = os.path.join(raw_dir, os.path.basename(url))
        download_file(url, filepath)
        raw_files[key] = filepath
    
    # Load data
    print("\n2. Loading KMNIST data...")
    train_images = load_mnist_images(raw_files['train_images'])
    train_labels = load_mnist_labels(raw_files['train_labels'])
    test_images = load_mnist_images(raw_files['test_images'])
    test_labels = load_mnist_labels(raw_files['test_labels'])
    
    print(f"   Training images: {train_images.shape}")
    print(f"   Test images: {test_images.shape}")
    
    # Check vowel distribution
    print("\n3. Analyzing KMNIST classes...")
    print("   KMNIST contains 10 hiragana characters:")
    for idx, char in enumerate(KMNIST_CLASSES):
        train_count = np.sum(train_labels == idx)
        test_count = np.sum(test_labels == idx)
        is_vowel = "✓ VOWEL" if idx in VOWEL_MAP else ""
        print(f"   Class {idx}: {char} - Train: {train_count}, Test: {test_count} {is_vowel}")
    
    print("\n⚠️  IMPORTANT NOTICE:")
    print("   KMNIST only contains 1 vowel: お (o)")
    print("   For full vowel coverage (あ い う え お), we need:")
    print("   - Kuzushiji-49 dataset (49 hiragana characters)")
    print("   - ETL Character Database")
    print("   - Or create synthetic dataset")
    
    # For now, let's organize the available vowel data
    print("\n4. Organizing available vowel data (お only)...")
    
    for split, images, labels in [('train', train_images, train_labels), 
                                   ('test', test_images, test_labels)]:
        # Only extract 'お' (class 0)
        if 0 in VOWEL_MAP:
            vowel_name = VOWEL_MAP[0]
            vowel_dir = os.path.join(output_dir, split, vowel_name)
            os.makedirs(vowel_dir, exist_ok=True)
            
            # Get images for this vowel
            vowel_indices = np.where(labels == 0)[0]
            
            print(f"   Processing {split}/{vowel_name}: {len(vowel_indices)} images")
            
            for idx in tqdm(vowel_indices, desc=f"   Saving {split}/{vowel_name}"):
                img = images[idx]
                
                # Convert to PIL Image
                pil_img = Image.fromarray(img, mode='L')
                
                # Resize to target size
                pil_img = pil_img.resize((output_size, output_size), Image.LANCZOS)
                
                # Save
                filename = f"{vowel_name}_{idx:05d}.png"
                filepath = os.path.join(vowel_dir, filename)
                pil_img.save(filepath)
    
    print("\n" + "=" * 80)
    print("DATASET PREPARATION SUMMARY")
    print("=" * 80)
    print(f"✓ KMNIST downloaded to: {raw_dir}")
    print(f"✓ Processed vowel data saved to: {output_dir}")
    print(f"✓ Image size: {output_size}×{output_size}")
    print("\n⚠️  LIMITATION:")
    print("   Only 'お' (o) vowel is available from KMNIST")
    print("   Need additional dataset for: あ い う え")
    print("\n📥 NEXT STEPS:")
    print("   1. Download Kuzushiji-49: http://codh.rois.ac.jp/kmnist/dataset/k49/")
    print("   2. Or use ETL Character Database")
    print("   3. Filter and add vowels: あ い う え")
    print("=" * 80)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Download and prepare Hiragana Vowel dataset')
    parser.add_argument('--data_dir', type=str, default='../dataset',
                        help='Output directory for dataset')
    parser.add_argument('--size', type=int, default=16,
                        help='Output image size (default: 16x16)')
    
    args = parser.parse_args()
    
    try:
        prepare_dataset(args.data_dir, args.size)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
