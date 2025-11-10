# Hiragana Vowel Generator using Conditional WGAN-GP

**LSI Contest 2025 - FPGA GAN Implementation**

Generate Japanese hiragana vowel characters (あいうえお) using Conditional Wasserstein GAN with Gradient Penalty, optimized for FPGA deployment on PYNQ-Z1.

---

## 📋 Project Overview

- **Model**: Conditional GAN (cGAN) with Wasserstein loss + Gradient Penalty
- **Task**: Generate 28×28 grayscale hiragana vowel images
- **Classes**: 5 vowels (あ い う え お)
- **Generator Size**: 553K parameters (~1.1 MB when quantized to INT16)
- **Target Hardware**: PYNQ-Z1 FPGA (Xilinx Zynq-7000)

---

## 🏗️ Architecture

### Generator (74 → 784)
```
Input: Noise (64) + Label Embedding (10) = 74 dimensions
├─ Linear(74 → 256) + ReLU
├─ Linear(256 → 512) + ReLU  
└─ Linear(512 → 784) + Tanh
Output: 28×28 image (784 pixels)
```

### Discriminator (794 → 1)
```
Input: Image (784) + Label Embedding (10) = 794 dimensions
├─ Linear(794 → 512) + LeakyReLU
├─ Linear(512 → 256) + LeakyReLU
└─ Linear(256 → 1)
Output: Wasserstein distance (no sigmoid!)
```

---

## 📊 Dataset

**Source**: [Kuzushiji-49 (K49)](http://codh.rois.ac.jp/kmnist/)

- **Classes used**: 0-4 (hiragana vowels only)
- **Training samples**: 24,777 images
- **Test samples**: 4,126 images
- **Resolution**: 28×28 grayscale
- **Format**: PNG images organized by class

**Class Mapping:**
```
0 → あ (a)
1 → い (i)
2 → う (u)
3 → え (e)
4 → お (o)
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone repository
git clone <repository-url>
cd full-sw

# Install dependencies
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- PyTorch 2.0+
- CUDA 11.8+ (for GPU training)
- torchvision, numpy, matplotlib, tqdm

### 2. Prepare Dataset

```bash
python prepare_dataset.py --output ../dataset/hiragana_vowels_28x28
```

This will:
- Download K49 dataset (~540 MB)
- Extract hiragana vowel classes (0-4)
- Organize into train/test folders
- Resize to 28×28 if needed

### 3. Train Model

```bash
# Train on GPU (recommended, ~4 hours)
python train.py --data_dir ../dataset/hiragana_vowels_28x28 --epochs 300 --gpu

# Train on CPU (slower, ~20+ hours)
python train.py --data_dir ../dataset/hiragana_vowels_28x28 --epochs 300
```

**Training Arguments:**
```
--data_dir       Dataset directory
--output_dir     Output directory for weights (default: weights/)
--sample_dir     Output directory for samples (default: samples/)
--epochs         Number of training epochs (default: 300)
--batch_size     Batch size (default: 64)
--lr             Learning rate (default: 5e-5)
--noise_dim      Noise vector dimension (default: 64)
--n_critic       Critic iterations per generator update (default: 5)
--lambda_gp      Gradient penalty lambda (default: 10.0)
--gpu            Use GPU if available
```

**Output:**
- `weights/generator_final.pth` - Trained generator
- `weights/critic_final.pth` - Trained critic (discriminator)
- `samples/epoch_*.png` - Sample images every 10 epochs
- `weights/checkpoint_epoch_*.pth` - Checkpoints every 50 epochs

### 4. Generate Samples

```bash
# Generate 10 samples per vowel
python inference.py --weights weights/generator_final.pth --samples 10 --gpu

# Generate custom number of samples
python inference.py --weights weights/generator_final.pth --samples 20 --output my_samples.png --gpu
```

**Output**: Grid image (5 rows × N columns) with generated hiragana vowels

---

## 📈 Training Results

**Model**: WGAN-GP, 300 epochs, RTX 4060 GPU

- **Training time**: ~4 hours
- **Final losses**:
  - Critic loss: -2.02 (Wasserstein distance)
  - Generator loss: 3.96
- **Quality**: Recognizable hiragana characters with good diversity
- **Stability**: No mode collapse (thanks to WGAN-GP!)

**Loss Evolution:**
```
Epoch   1: C_loss: -10.95, G_loss: -3.35
Epoch  50: C_loss:   0.09, G_loss: 41.73  (diverged with vanilla loss)
Epoch 100: C_loss:  -2.31, G_loss:  4.68  (recovered)
Epoch 300: C_loss:  -2.02, G_loss:  3.96  (converged!)
```

---

## 🔧 FPGA Implementation (Upcoming)

### Hardware Requirements
- **Board**: PYNQ-Z1 (Xilinx Zynq-7000)
- **FPGA Resources**:
  - LUTs: ~15K / 53K available
  - DSPs: ~64 / 220 available
  - BRAM: ~1.1 MB / 630 KB available (needs optimization!)

### Implementation Strategy

1. **Weight Quantization**: Float32 → INT16 (50% size reduction)
2. **Memory Optimization**: 
   - Store weights in DDR (512 MB available)
   - Stream layer weights to BRAM during inference
   - Optional: 50% weight pruning to fit in BRAM
3. **Parallelization**: 64 DSP units for parallel MAC operations
4. **Target Latency**: < 10 ms per image (vs 0.5 ms GPU, but 38x less power!)

### Next Steps

See `docs/fpga_implementation.md` for detailed guide:
1. Export weights (PyTorch → numpy → C arrays)
2. Write HLS C++ kernels (matrix multiply, activations)
3. Create Vivado block design (PS + PL integration)
4. Generate bitstream and test on PYNQ

---

## 📁 Project Structure

```
full-sw/
├── model.py              # Generator & Discriminator architecture
├── train.py              # Training script (WGAN-GP)
├── inference.py          # Generate samples
├── prepare_dataset.py    # Dataset preparation
├── requirements.txt      # Python dependencies
├── README.md            # This file
│
├── weights/             # Trained model weights
│   ├── generator_final.pth
│   ├── critic_final.pth
│   └── checkpoint_epoch_*.pth
│
├── samples/             # Generated samples during training
│   └── epoch_*.png
│
└── archive/             # Old experiments
    └── ...
```

---

## 🎯 Model Details

### Generator Statistics
- **Total parameters**: 553,026
- **Memory (Float32)**: 2,160 KB
- **Memory (INT16)**: 1,080 KB (FPGA-ready!)
- **Breakdown**:
  - Embedding: 50 params
  - Layer 1: 19,200 weights + 256 bias
  - Layer 2: 131,072 weights + 512 bias
  - Layer 3: 401,408 weights + 784 bias

### Training Hyperparameters
```yaml
loss: Wasserstein + Gradient Penalty
optimizer: RMSprop
learning_rate: 5e-5
batch_size: 64
critic_iterations: 5
lambda_gp: 10.0
noise_dim: 64
epochs: 300
```

---

## 📝 Citation

If you use this code for your research or project, please cite:

```
@misc{hiragana-gan-2025,
  title={Hiragana Vowel Generator using Conditional WGAN-GP for FPGA},
  author={LSI Contest Team},
  year={2025},
  howpublished={LSI Contest 2025}
}
```

**Dataset:**
```
@article{clanuwat2018deep,
  title={Deep Learning for Classical Japanese Literature},
  author={Clanuwat, Tarin and Bober-Irizar, Mikel and Kitamoto, Asanobu and Lamb, Alex and Yamamoto, Kazuaki and Ha, David},
  journal={arXiv preprint arXiv:1812.01718},
  year={2018}
}
```

---

## 📧 Contact

For questions or issues:
- **Project**: LSI Contest 2025
- **Team**: [Your Team Name]
- **Email**: [Your Email]

---

## 📜 License

This project is licensed under the MIT License - see LICENSE file for details.

**Note**: K49 dataset is provided by CODH (Center for Open Data in the Humanities) under CC BY-SA 4.0 license.
