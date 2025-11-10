"""
Check K49 class mapping untuk verify vowel indices
"""
import numpy as np
import os
from PIL import Image

# Load K49 data
raw_dir = '../dataset/k49_raw'
train_data = np.load(os.path.join(raw_dir, 'k49-train-labels.npz'))
train_labels = train_data['arr_0']

train_imgs = np.load(os.path.join(raw_dir, 'k49-train-imgs.npz'))
train_images = train_imgs['arr_0']

# K49 official mapping (49 hiragana)
K49_CLASSES = [
    'お', 'き', 'す', 'つ', 'な', 'は', 'ま', 'や', 'れ', 'を',  # 0-9
    'あ', 'い', 'う', 'え', 'か', 'く', 'け', 'こ', 'さ', 'し',  # 10-19
    'せ', 'そ', 'た', 'ち', 'て', 'と', 'に', 'ぬ', 'ね', 'の',  # 20-29
    'ひ', 'ふ', 'へ', 'ほ', 'み', 'む', 'め', 'も', 'ゆ', 'よ',  # 30-39
    'ら', 'り', 'る', 'ろ', 'わ', 'ゐ', 'ゑ', 'ん', 'ー'         # 40-48
]

print("K49 VOWEL VERIFICATION")
print("=" * 80)

# Check each potential vowel class
vowel_candidates = [
    (0, 'お', 'o'),
    (10, 'あ', 'a'),
    (11, 'い', 'i'),
    (12, 'う', 'u'),
    (13, 'え', 'e'),
]

print("\nChecking K49 class mapping:")
for class_idx, expected_hiragana, vowel_name in vowel_candidates:
    count = np.sum(train_labels == class_idx)
    actual_hiragana = K49_CLASSES[class_idx]
    match = "✅" if actual_hiragana == expected_hiragana else "❌"
    print(f"Class {class_idx:2d}: {actual_hiragana} (expected: {expected_hiragana}) {match} - {count:5d} samples")
    
    # Save sample image untuk visual verification
    sample_dir = '../dataset/k49_samples'
    os.makedirs(sample_dir, exist_ok=True)
    
    sample_indices = np.where(train_labels == class_idx)[0][:5]
    for i, idx in enumerate(sample_indices):
        img = train_images[idx]
        pil_img = Image.fromarray(img, mode='L')
        filename = f"class_{class_idx:02d}_{actual_hiragana}_{vowel_name}_sample{i+1}.png"
        pil_img.save(os.path.join(sample_dir, filename))
    
    print(f"         Saved 5 samples to: {sample_dir}/")

print("\n" + "=" * 80)
print("✅ Visual samples saved!")
print(f"   Check: {sample_dir}/")
print("   Verify hiragana characters match expected vowels")
print("=" * 80)
