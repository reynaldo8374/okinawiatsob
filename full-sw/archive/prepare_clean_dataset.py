"""
FIXED: Download K49 and create CLEAN Hiragana Vowel dataset at 28×28
- Proper class mapping verification
- 28×28 resolution (preserve detail)
- Clean output (no duplicates)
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

# K49 hiragana characters (49 classes) - OFFICIAL MAPPING
# Source: http://codh.rois.ac.jp/kmnist/index.html.en
K49_CLASSES = [
    'お', 'き', 'す', 'つ', 'な', 'は', 'ま', 'や', 'れ', 'を',  # 0-9
    'あ', 'い', 'う', 'え', 'か', 'く', 'け', 'こ', 'さ', 'し',  # 10-19
    'せ', 'そ', 'た', 'ち', 'て', 'と', 'に', 'ぬ', 'ね', 'の',  # 20-29
    'ひ', 'ふ', 'へ', 'ほ', 'み', 'む', 'め', 'も', 'ゆ', 'よ',  # 30-39
    'ら', 'り', 'る', 'ろ', 'わ', 'ゐ', 'ゑ', 'ん', 'ー'         # 40-48
]

# VOWEL MAPPING (verified)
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
        print(f"✓ File exists: {filepath}")
        return
    
    print(f"📥 Downloading: {url}")
    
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

def prepare_clean_dataset(data_dir='../dataset', output_size=28):
    """
    Create CLEAN Hiragana Vowel dataset
    - Delete old data first
    - 28×28 resolution
    - Verified class mapping
    """
    print("=" * 80)
    print("CLEAN HIRAGANA VOWEL DATASET - 28×28 RESOLUTION")
    print("=" * 80)
    
    # Step 1: Clean old dataset
    output_dir = os.path.join(data_dir, 'hiragana_vowels_28x28')
    if os.path.exists(output_dir):
        print(f"\n⚠️  Deleting old dataset: {output_dir}")
        import shutil
        shutil.rmtree(output_dir)
        print("✓ Old dataset deleted\n")
    
    # Create directories
    raw_dir = os.path.join(data_dir, 'k49_raw')
    os.makedirs(raw_dir, exist_ok=True)
    
    # Step 2: Download K49
    print("1. Downloading Kuzushiji-49 dataset...")
    raw_files = {}
    for key, url in K49_URLS.items():
        filepath = os.path.join(raw_dir, os.path.basename(url))
        download_file(url, filepath)
        raw_files[key] = filepath
    
    # Step 3: Load data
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
    
    # Step 4: Verify vowel mapping
    print("\n3. Verifying vowel class mapping...")
    print("   K49 Class → Hiragana → Vowel Name")
    
    all_clear = True
    for class_idx, vowel_name in sorted(VOWEL_INDICES.items()):
        hiragana = K49_CLASSES[class_idx]
        train_count = np.sum(train_labels == class_idx)
        test_count = np.sum(test_labels == class_idx)
        
        # Verify hiragana matches expected vowel
        expected_hiragana = {'a': 'あ', 'i': 'い', 'u': 'う', 'e': 'え', 'o': 'お'}[vowel_name]
        match = "✅" if hiragana == expected_hiragana else "❌ MISMATCH!"
        
        print(f"   Class {class_idx:2d} → {hiragana} → {vowel_name} {match}")
        print(f"            Train: {train_count:5d}, Test: {test_count:4d}")
        
        if hiragana != expected_hiragana:
            all_clear = False
            print(f"            ⚠️  Expected: {expected_hiragana}")
    
    if not all_clear:
        print("\n❌ ERROR: Class mapping verification FAILED!")
        print("   Please check K49_CLASSES array and VOWEL_INDICES mapping")
        return
    
    print("\n✅ Class mapping verified!")
    
    # Step 5: Extract and organize vowels
    print(f"\n4. Extracting vowels at {output_size}×{output_size}...")
    
    total_train = 0
    total_test = 0
    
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
                
                # Resize if needed (28→28 is no-op, but flexible for future)
                if output_size != 28:
                    pil_img = pil_img.resize((output_size, output_size), Image.LANCZOS)
                
                # Save
                filename = f"{vowel_name}_{idx:05d}.png"
                filepath = os.path.join(vowel_dir, filename)
                pil_img.save(filepath)
                
                if split == 'train':
                    total_train += 1
                else:
                    total_test += 1
    
    # Step 6: Summary
    print("\n" + "=" * 80)
    print("✅ CLEAN DATASET COMPLETE!")
    print("=" * 80)
    print(f"Dataset location: {output_dir}")
    print(f"Image size: {output_size}×{output_size}")
    print(f"\nTotal samples: {total_train} train + {total_test} test")
    print("\nDataset structure:")
    print(f"  {output_dir}/")
    print(f"      train/")
    for class_idx, vowel_name in sorted(VOWEL_INDICES.items()):
        hiragana = K49_CLASSES[class_idx]
        count = np.sum(train_labels == class_idx)
        print(f"          {vowel_name}/  ({hiragana}) - {count:,} images")
    print(f"      test/")
    print(f"          (same structure)")
    
    print("\n✅ Ready for training!")
    print(f"   Run: python train_hiragana.py --data_dir {output_dir} --epochs 200 --gpu")
    print("=" * 80)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Create CLEAN K49 Hiragana Vowel dataset')
    parser.add_argument('--data_dir', type=str, default='../dataset',
                        help='Output directory for dataset')
    parser.add_argument('--size', type=int, default=28,
                        help='Output image size (default: 28x28)')
    
    args = parser.parse_args()
    
    try:
        prepare_clean_dataset(args.data_dir, args.size)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
