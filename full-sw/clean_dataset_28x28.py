# -*- coding: utf-8 -*-
"""
CLEAN K49 Hiragana Vowel Dataset Preparation - 28x28
- Verified class mapping
- No duplicates
- Clean folder structure
downloads train images and labels, with test images and labes
"""

import os
import numpy as np
import urllib.request
from PIL import Image
from tqdm import tqdm

# K49 download URLs
K49_URLS = {
    'train_images': 'http://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-imgs.npz',
    'train_labels': 'http://codh.rois.ac.jp/kmnist/dataset/k49/k49-train-labels.npz',
    'test_images': 'http://codh.rois.ac.jp/kmnist/dataset/k49/k49-test-imgs.npz',
    'test_labels': 'http://codh.rois.ac.jp/kmnist/dataset/k49/k49-test-labels.npz',
}

# Vowel mapping: K49 class index -> folder name
# VERIFIED from k49_classmap.csv:
#   Class 0 = U+3042 (hiragana a)
#   Class 1 = U+3044 (hiragana i)
#   Class 2 = U+3046 (hiragana u)
#   Class 3 = U+3048 (hiragana e)
#   Class 4 = U+304A (hiragana o)
VOWEL_MAP = {
    0: 'a',  # U+3042 - hiragana 'a'
    1: 'i',  # U+3044 - hiragana 'i'
    2: 'u',  # U+3046 - hiragana 'u'
    3: 'e',  # U+3048 - hiragana 'e'
    4: 'o',  # U+304A - hiragana 'o'
}

def download_file(url, filepath):
    """Download with progress bar"""
    if os.path.exists(filepath):
        print(f"[OK] File exists: {os.path.basename(filepath)}")
        return
    
    print(f"[DL] Downloading: {os.path.basename(filepath)}...")
    
    class ProgressBar():
        def __init__(self):
            self.pbar = None
        
        def __call__(self, count, block_size, total_size):
            if self.pbar is None:
                self.pbar = tqdm(total=total_size, unit='B', unit_scale=True)
            self.pbar.update(block_size)
    
    urllib.request.urlretrieve(url, filepath, ProgressBar())
    print("[OK] Download complete\n")

def main():
    print("=" * 80)
    print("CLEAN HIRAGANA VOWEL DATASET - 28x28")
    print("=" * 80)
    
    # Paths
    raw_dir = '../dataset/k49_raw'
    output_dir = '../dataset/hiragana_vowels_28x28'
    
    # Clean old output
    if os.path.exists(output_dir):
        print(f"\n[CLEAN] Removing old dataset: {output_dir}")
        import shutil
        shutil.rmtree(output_dir)
        print("[OK] Cleaned\n")
    
    os.makedirs(raw_dir, exist_ok=True)
    
    # Download K49
    print("\n1. DOWNLOADING K49 DATASET")
    print("-" * 80)
    raw_files = {}
    for key, url in K49_URLS.items():
        filepath = os.path.join(raw_dir, os.path.basename(url))
        download_file(url, filepath)
        raw_files[key] = filepath
    
    # Load data
    print("\n2. LOADING DATA")
    print("-" * 80)
    train_imgs_data = np.load(raw_files['train_images'])
    train_images = train_imgs_data['arr_0']
    train_labels_data = np.load(raw_files['train_labels'])
    train_labels = train_labels_data['arr_0']
    
    test_imgs_data = np.load(raw_files['test_images'])
    test_images = test_imgs_data['arr_0']
    test_labels_data = np.load(raw_files['test_labels'])
    test_labels = test_labels_data['arr_0']
    
    print(f"[OK] Training: {train_images.shape}")
    print(f"[OK] Test: {test_images.shape}")
    
    # Check vowel distribution
    print("\n3. VOWEL DISTRIBUTION")
    print("-" * 80)
    print(f"{'Class':<8} {'Vowel':<8} {'Train':<10} {'Test':<10}")
    print("-" * 80)
    
    total_train = 0
    total_test = 0
    
    for class_idx in sorted(VOWEL_MAP.keys()):
        vowel_name = VOWEL_MAP[class_idx]
        train_count = np.sum(train_labels == class_idx)
        test_count = np.sum(test_labels == class_idx)
        total_train += train_count
        total_test += test_count
        
        print(f"{class_idx:<8} {vowel_name:<8} {train_count:<10} {test_count:<10}")
    
    print("-" * 80)
    print(f"{'TOTAL':<8} {'':<8} {total_train:<10} {total_test:<10}")
    print()
    
    # Extract vowels
    print("\n4. EXTRACTING VOWELS (28x28)")
    print("-" * 80)
    
    for split, images, labels in [('train', train_images, train_labels),
                                   ('test', test_images, test_labels)]:
        
        for class_idx, vowel_name in VOWEL_MAP.items():
            vowel_dir = os.path.join(output_dir, split, vowel_name)
            os.makedirs(vowel_dir, exist_ok=True)
            
            # Get indices for this vowel
            vowel_indices = np.where(labels == class_idx)[0]
            
            print(f"[{split.upper()}] Saving {vowel_name}: {len(vowel_indices)} images")
            
            for idx in tqdm(vowel_indices, desc=f"    {split}/{vowel_name}"):
                img = images[idx]
                
                # Save as PNG (28x28, no resize needed)
                pil_img = Image.fromarray(img, mode='L')
                
                filename = f"{vowel_name}_{idx:05d}.png"
                filepath = os.path.join(vowel_dir, filename)
                pil_img.save(filepath)
    
    # Summary
    print("\n" + "=" * 80)
    print("[SUCCESS] CLEAN DATASET READY!")
    print("=" * 80)
    print(f"Location: {output_dir}")
    print(f"Size: 28x28 grayscale")
    print(f"Total: {total_train} train + {total_test} test")
    print()
    print("Structure:")
    print(f"  {output_dir}/")
    print("      train/")
    for class_idx in sorted(VOWEL_MAP.keys()):
        vowel_name = VOWEL_MAP[class_idx]
        count = np.sum(train_labels == class_idx)
        print(f"          {vowel_name}/  ({count:,} images)")
    print("      test/")
    print("          (same structure)")
    print()
    print("[NEXT] Train model:")
    print(f"  python train_hiragana_28x28.py --data_dir {output_dir} --epochs 200 --gpu")
    print("=" * 80)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
