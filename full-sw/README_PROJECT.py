"""
Hiragana Vowel Generator using Conditional WGAN-GP
====================================================

Project Structure:
------------------
├── model.py              - Generator & Discriminator architecture
├── train.py              - Training script (WGAN-GP)
├── inference.py          - Generate samples from trained model
├── prepare_dataset.py    - Download & prepare K49 dataset
├── export_weights.py     - Export weights for FPGA (TODO)
├── requirements.txt      - Python dependencies
└── configs/
    └── default.yaml      - Training hyperparameters

Model Details:
--------------
- Architecture: Conditional GAN (cGAN)
- Training: Wasserstein GAN with Gradient Penalty (WGAN-GP)
- Classes: 5 hiragana vowels (あ い う え お)
- Output: 28×28 grayscale images
- Generator params: 553,026
- Target hardware: PYNQ-Z1 FPGA

Dataset:
--------
- Source: Kuzushiji-49 (K49)
- Classes used: 0-4 (hiragana vowels)
- Training samples: 24,777
- Test samples: 4,126

Training Details:
-----------------
- Loss: Wasserstein + Gradient Penalty (λ=10)
- Optimizer: RMSprop (lr=5e-5)
- Critic iterations: 5
- Batch size: 64
- Epochs: 300
- Time: ~4 hours (RTX 4060)

Usage:
------
1. Prepare dataset:
   python prepare_dataset.py --output ../dataset/hiragana_vowels_28x28

2. Train model:
   python train.py --data_dir ../dataset/hiragana_vowels_28x28 --epochs 300 --gpu

3. Generate samples:
   python inference.py --weights weights/generator_final.pth --samples 10 --gpu

For FPGA Implementation:
------------------------
See docs/fpga_implementation.md

Authors: LSI Contest 2025
Date: November 2025
"""

__version__ = "1.0.0"
__author__ = "LSI Contest Team"
