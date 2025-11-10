"""
Conditional GAN for Japanese Hiragana Vowels (28x28)
====================================================
Optimized for FPGA Implementation (PYNQ-Z1)

Architecture:
- Generator: 3 fully-connected layers (74 → 256 → 512 → 784)
- Discriminator: 3 fully-connected layers (794 → 512 → 256 → 1)
- Activation: ReLU (hidden), Tanh (output), LeakyReLU (discriminator)

Classes: 5 hiragana vowels
- 0: あ (a)
- 1: い (i)  
- 2: う (u)
- 3: え (e)
- 4: お (o)

Output: 28×28 grayscale images

Model Size:
- Generator: 553,026 parameters (2.16 MB Float32, 1.08 MB INT16)
- Discriminator: 538,675 parameters (training only)

Target Hardware: PYNQ-Z1 (Xilinx Zynq-7000)
- LUTs: ~15K / 53K
- DSPs: ~64 / 220
- BRAM: ~1.1 MB / 630 KB (need DDR streaming or pruning)

Authors: LSI Contest 2025
Date: November 2025
"""

import torch
import torch.nn as nn

class ConditionalGenerator(nn.Module):
    def __init__(self, noise_dim=64, num_classes=5, embed_dim=10, img_size=28):
        super(ConditionalGenerator, self).__init__()
        self.noise_dim = noise_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.img_size = img_size
        
        # Label embedding
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        
        # Generator network: Expanded for 28×28 (784 pixels)
        # Input: noise (64) + embedding (10) = 74
        self.model = nn.Sequential(
            nn.Linear(noise_dim + embed_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, img_size * img_size),
            nn.Tanh()
        )
        
    def forward(self, noise, labels):
        # Embed labels
        label_embed = self.label_embedding(labels)
        
        # Concatenate noise and label embedding
        gen_input = torch.cat([noise, label_embed], dim=1)
        
        # Generate image
        img = self.model(gen_input)
        img = img.view(-1, 1, self.img_size, self.img_size)
        
        return img
    
    def count_parameters(self):
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class ConditionalDiscriminator(nn.Module):
    def __init__(self, num_classes=5, embed_dim=10, img_size=28):
        super(ConditionalDiscriminator, self).__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.img_size = img_size
        
        # Label embedding
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        
        # Discriminator network: Expanded for 28×28
        # Input: flattened image (784) + embedding (10) = 794
        self.model = nn.Sequential(
            nn.Linear(img_size * img_size + embed_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
    def forward(self, img, labels):
        # Flatten image
        img_flat = img.view(img.size(0), -1)
        
        # Embed labels
        label_embed = self.label_embedding(labels)
        
        # Concatenate image and label embedding
        disc_input = torch.cat([img_flat, label_embed], dim=1)
        
        # Discriminate
        validity = self.model(disc_input)
        
        return validity
    
    def count_parameters(self):
        """Count trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_models(noise_dim=64, num_classes=5, embed_dim=10, img_size=28, device='cpu'):
    """
    Create Generator and Discriminator models
    
    Args:
        noise_dim: Dimension of noise vector (default: 64)
        num_classes: Number of classes (default: 5 for vowels)
        embed_dim: Dimension of label embedding (default: 10)
        img_size: Output image size (default: 28)
        device: Device to create models on ('cpu' or 'cuda')
    
    Returns:
        generator, discriminator
    """
    generator = ConditionalGenerator(noise_dim, num_classes, embed_dim, img_size).to(device)
    discriminator = ConditionalDiscriminator(num_classes, embed_dim, img_size).to(device)
    
    return generator, discriminator

def print_model_info(generator, discriminator):
    """Print model architecture and parameter count"""
    print("=" * 60)
    print("CONDITIONAL GAN FOR HIRAGANA VOWELS (28x28)")
    print("=" * 60)
    print(f"Classes: {generator.num_classes} (a i u e o vowels)")
    print(f"Output: {generator.img_size}x{generator.img_size} grayscale")
    print("Target FPGA: PYNQ-Z1 (Xilinx Zynq-7000)")
    print()
    
    print("Generator Architecture:")
    print(generator)
    gen_params = generator.count_parameters()
    print(f"Generator Parameters: {gen_params:,}")
    print()
    
    print("Discriminator Architecture:")
    print(discriminator)
    disc_params = discriminator.count_parameters()
    print(f"Discriminator Parameters: {disc_params:,}")
    print()
    
    total_params = gen_params + disc_params
    print(f"Total Parameters (Training): {total_params:,}")
    print(f"Inference Parameters (Generator only): {gen_params:,}")
    print()
    
    # Memory estimation (Generator only untuk FPGA)
    mem_float32 = (gen_params * 4) / 1024  # KB
    mem_int16 = (gen_params * 2) / 1024    # KB
    
    print("Memory Requirements (Generator only):")
    print(f"  Float32: {mem_float32:.2f} KB")
    print(f"  INT16:   {mem_int16:.2f} KB (50% reduction)")
    print("=" * 60)

# Test model
if __name__ == "__main__":
    print("Testing Conditional GAN model (28×28)...\n")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    # Create models
    generator, discriminator = create_models(device=device)
    
    # Print info
    print_model_info(generator, discriminator)
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 4
    noise = torch.randn(batch_size, 64).to(device)
    labels = torch.randint(0, 5, (batch_size,)).to(device)
    
    with torch.no_grad():
        fake_images = generator(noise, labels)
        disc_output = discriminator(fake_images, labels)
    
    print(f"✅ Generator output shape: {fake_images.shape}")
    print(f"✅ Discriminator output shape: {disc_output.shape}")
    print(f"✅ Generated images shape: {fake_images.shape}")
    print("\n✅ Model test passed!")
