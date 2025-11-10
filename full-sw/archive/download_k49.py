"""
Download Kuzushiji-49 dataset and extract ALL 5 hiragana vowels
Dataset: http://codh.rois.ac.jp/kmnist/dataset/k49/

Kuzushiji-49 contains 49 hiragana characters including all vowels:
- あ (a) - Class 0
- い (i) - Need to find
- う (u) - Need to find  
- え (e) - Need to find
- お (o) - Need to find
"""

import os
import numpy as np
import urllib.request
from PIL import Image
from tqdm import tqdm

# K49 URLs
K49_URLS = {
    'train_images': 'http://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-imgs.npz',
    'train_labels': 'http://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-labels.npz',
    'test_images': 'http://codh.rois.ac.jp/kmnist/dataset/k49/k49-test-imgs.npz',
    'test_labels': 'http://codh.rois.ac.jp/kmnist/dataset/k49/k49-test-labels.npz',
}

# K49 hiragana characters (49 classes)
# Source: http://codh.rois.ac.jp/kmnist/index.html.en
K49_CLASSES = [
    'お', 'き', 'す', 'つ', 'な', 'は', 'ま', 'や', 'れ', 'を',  # 0-9 (same as KMNIST)
    'あ', 'い', 'う', 'え', 'か', 'く', 'け', 'こ', 'さ', 'し',  # 10-19
    'せ', 'そ', 'た', 'ち', 'て', 'と', 'に', 'ぬ', 'ね', 'の',  # 20-29
    'ひ', 'ふ', 'へ', 'ほ', 'み', 'む', 'め', 'も', 'ゆ', 'よ',  # 30-39
    'ら', 'り', 'る', 'ろ', 'わ', 'ゐ', 'ゑ', 'ん', 'ー'         # 40-48
]

# Vowel indices in K49
VOWEL_INDICES = {
    10: 'a',  # あ
    11: 'i',  # い
    12: 'u',  # う
    13: 'e',  # え
    0: 'o',   # お
}

def download_file(url, filepath):
    """Download file with progress bar"""
    if os.path.exists(filepath):
        print(f"✓ File already exists: {filepath}")
        return
    
    print(f"📥 Downloading: {url}")
    print(f"   Target: {filepath}")
    
    class DownloadProgressBar():
        def __init__(self):
            self.pbar = None
        
        def __call__(self, count, block_size, total_size):
            if self.pbar is None:
                self.pbar = tqdm(total=total_size, unit='B', unit_scale=True)
            downloaded = count * block_size
            self.pbar.update(block_size)
    
    urllib.request.urlretrieve(url, filepath, DownloadProgressBar())
    print("✓ Download complete!\n")

def prepare_k49_dataset(data_dir='../dataset', output_size=16):
    """
    Download K49 and extract hiragana vowels
    """
    print("=" * 80)
    print("KUZUSHIJI-49 VOWEL DATASET PREPARATION")
    print("=" * 80)
    print("This will download ~270MB of data (K49 dataset)")
    print("=" * 80)
    
    # Create directories
    raw_dir = os.path.join(data_dir, 'k49_raw')
    output_dir = os.path.join(data_dir, 'hiragana_vowels')
    os.makedirs(raw_dir, exist_ok=True)
    
    # Download K49
    print("\n1. Downloading Kuzushiji-49 dataset...")
    raw_files = {}
    for key, url in K49_URLS.items():
        filepath = os.path.join(raw_dir, os.path.basename(url))
        download_file(url, filepath)
        raw_files[key] = filepath
    
    # Load data
    print("\n2. Loading K49 data...")
    train_data = np.load(raw_files['train_images'])
    train_images = train_data['arr_0']
    train_data = np.load(raw_files['train_labels'])
    train_labels = train_data['arr_0']
    
    test_data = np.load(raw_files['test_images'])
    test_images = test_data['arr_0']
    test_data = np.load(raw_files['test_labels'])
    test_labels = test_data['arr_0']
    
    print(f"   Training images: {train_images.shape}")
    print(f"   Test images: {test_images.shape}")
    
    # Check vowel distribution
    print("\n3. Analyzing vowel distribution in K49...")
    print("   Found 5 hiragana vowels:")
    total_train = 0
    total_test = 0
    
    for class_idx, vowel_name in VOWEL_INDICES.items():
        train_count = np.sum(train_labels == class_idx)
        test_count = np.sum(test_labels == class_idx)
        total_train += train_count
        total_test += test_count
        hiragana = K49_CLASSES[class_idx]
        print(f"   Class {class_idx:2d}: {hiragana} ({vowel_name}) - Train: {train_count:5d}, Test: {test_count:4d}")
    
    print(f"\n   Total vowel samples:")
    print(f"   - Training: {total_train}")
    print(f"   - Test: {total_test}")
    
    # Extract and organize vowels
    print(f"\n4. Extracting and resizing vowels to {output_size}×{output_size}...")
    
    for split, images, labels in [('train', train_images, train_labels), 
                                   ('test', test_images, test_labels)]:
        
        for class_idx, vowel_name in VOWEL_INDICES.items():
            vowel_dir = os.path.join(output_dir, split, vowel_name)
            os.makedirs(vowel_dir, exist_ok=True)
            
            # Get images for this vowel
            vowel_indices = np.where(labels == class_idx)[0]
            hiragana = K49_CLASSES[class_idx]
            
            print(f"   Processing {split}/{vowel_name} ({hiragana}): {len(vowel_indices)} images")
            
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
    print("✅ DATASET PREPARATION COMPLETE!")
    print("=" * 80)
    print(f"Dataset location: {output_dir}")
    print(f"Image size: {output_size}×{output_size}")
    print("\nDataset structure:")
    print(f"  {output_dir}/")
    print(f"      train/")
    print(f"          a/  (あ) - ~{np.sum(train_labels == 10):,} images")
    print(f"          i/  (い) - ~{np.sum(train_labels == 11):,} images")
    print(f"          u/  (う) - ~{np.sum(train_labels == 12):,} images")
    print(f"          e/  (え) - ~{np.sum(train_labels == 13):,} images")
    print(f"          o/  (お) - ~{np.sum(train_labels == 0):,} images")
    print(f"      test/")
    print(f"          (same structure)")
    print("\n✅ Ready for training!")
    print("   Run: python train_hiragana.py --data_dir ../dataset/hiragana_vowels --epochs 200 --gpu")
    print("=" * 80)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Download K49 and prepare Hiragana Vowel dataset')
    parser.add_argument('--data_dir', type=str, default='../dataset',
                        help='Output directory for dataset')
    parser.add_argument('--size', type=int, default=16,
                        help='Output image size (default: 16x16)')
    
    args = parser.parse_args()
    
    try:
        prepare_k49_dataset(args.data_dir, args.size)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
