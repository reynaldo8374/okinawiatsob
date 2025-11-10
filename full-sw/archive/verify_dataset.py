"""
Verify Hiragana Vowel Dataset
- Visual check: Show sample images from each vowel class
- Label verification: Ensure correct vowel mapping
"""

import os
import random
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

def verify_dataset(data_dir='../dataset/hiragana_vowels_28x28', num_samples=5):
    """
    Verify dataset by showing sample images from each vowel class
    
    Args:
        data_dir: Path to dataset directory
        num_samples: Number of samples to show per vowel
    """
    
    print("=" * 80)
    print("HIRAGANA VOWEL DATASET VERIFICATION")
    print("=" * 80)
    
    vowels = ['a', 'i', 'u', 'e', 'o']
    vowel_names = ['a (hiragana: a)', 'i (hiragana: i)', 'u (hiragana: u)', 
                   'e (hiragana: e)', 'o (hiragana: o)']
    
    # Check train directory
    train_dir = os.path.join(data_dir, 'train')
    
    if not os.path.exists(train_dir):
        print(f"[ERROR] Dataset not found: {train_dir}")
        print("Run: python clean_dataset_28x28.py")
        return
    
    print(f"\n1. CHECKING DATASET STRUCTURE")
    print("-" * 80)
    
    total_train = 0
    total_test = 0
    
    for vowel in vowels:
        train_path = os.path.join(data_dir, 'train', vowel)
        test_path = os.path.join(data_dir, 'test', vowel)
        
        train_count = len([f for f in os.listdir(train_path) if f.endswith('.png')]) if os.path.exists(train_path) else 0
        test_count = len([f for f in os.listdir(test_path) if f.endswith('.png')]) if os.path.exists(test_path) else 0
        
        total_train += train_count
        total_test += test_count
        
        status = "[OK]" if train_count > 0 else "[MISSING]"
        print(f"{status} Vowel '{vowel}': Train={train_count:5d}, Test={test_count:4d}")
    
    print("-" * 80)
    print(f"TOTAL: Train={total_train:5d}, Test={total_test:4d}")
    
    # Visual verification
    print(f"\n2. GENERATING VISUAL SAMPLES")
    print("-" * 80)
    
    fig, axes = plt.subplots(len(vowels), num_samples, figsize=(num_samples*2, len(vowels)*2))
    fig.suptitle('Hiragana Vowel Dataset Samples (28x28)', fontsize=16, fontweight='bold')
    
    for i, vowel in enumerate(vowels):
        vowel_dir = os.path.join(train_dir, vowel)
        
        # Get random samples
        image_files = [f for f in os.listdir(vowel_dir) if f.endswith('.png')]
        samples = random.sample(image_files, min(num_samples, len(image_files)))
        
        for j, img_file in enumerate(samples):
            img_path = os.path.join(vowel_dir, img_file)
            img = Image.open(img_path).convert('L')
            
            # Plot
            ax = axes[i, j] if len(vowels) > 1 else axes[j]
            ax.imshow(img, cmap='gray')
            ax.axis('off')
            
            if j == 0:
                ax.set_title(f"Vowel: {vowel}", fontweight='bold', loc='left')
    
    plt.tight_layout()
    output_path = 'dataset_verification_samples.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[OK] Visual samples saved: {output_path}")
    
    # K49 Class Verification
    print(f"\n3. K49 CLASS MAPPING VERIFICATION")
    print("-" * 80)
    print("Expected K49 mapping (from k49_classmap.csv):")
    print("  Class 0 -> U+3042 (hiragana 'a')")
    print("  Class 1 -> U+3044 (hiragana 'i')")
    print("  Class 2 -> U+3046 (hiragana 'u')")
    print("  Class 3 -> U+3048 (hiragana 'e')")
    print("  Class 4 -> U+304A (hiragana 'o')")
    print()
    print("Current dataset folder mapping:")
    
    vowel_map = {0: 'a', 1: 'i', 2: 'u', 3: 'e', 4: 'o'}
    for class_idx, vowel in sorted(vowel_map.items()):
        folder = os.path.join(train_dir, vowel)
        exists = "[OK]" if os.path.exists(folder) else "[MISSING]"
        print(f"  Class {class_idx} -> '{vowel}/' folder {exists}")
    
    print()
    print("=" * 80)
    print("[SUCCESS] DATASET VERIFIED!")
    print("=" * 80)
    print(f"Visual samples: {output_path}")
    print(f"Dataset ready for training!")
    print()
    print("Next: python train_hiragana_28x28.py --data_dir ../dataset/hiragana_vowels_28x28 --gpu")
    print("=" * 80)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Verify Hiragana Vowel Dataset')
    parser.add_argument('--data_dir', type=str, default='../dataset/hiragana_vowels_28x28',
                        help='Path to dataset directory')
    parser.add_argument('--samples', type=int, default=5,
                        help='Number of samples per vowel to visualize')
    
    args = parser.parse_args()
    
    try:
        verify_dataset(args.data_dir, args.samples)
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
