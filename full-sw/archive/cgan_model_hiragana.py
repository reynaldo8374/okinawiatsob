"""
Conditional GAN for Japanese Hiragana Vowels (16x16)
Optimized for FPGA Implementation (PYNQ-Z1)
- 5 classes: あ い う え お
- Output: 16x16 grayscale images
- Parameters: ~63K (Generator only)
- INT16 quantization ready
"""

import torch
import torch.nn as nn

class ConditionalGenerator(nn.Module):
    def __init__(self, noise_dim=64, num_classes=5, embed_dim=10, img_size=16):
        super(ConditionalGenerator, self).__init__()
        self.noise_dim = noise_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.img_size = img_size
        
        # Label embedding
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        
        # Generator network: 3 layers (optimized for FPGA)
        # Input: noise (64) + embedding (10) = 74
        self.model = nn.Sequential(
            nn.Linear(noise_dim + embed_dim, 192),
            nn.ReLU(),
            nn.Linear(192, 256),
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
    def __init__(self, num_classes=5, embed_dim=10, img_size=16):
        super(ConditionalDiscriminator, self).__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.img_size = img_size
        
        # Label embedding
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        
        # Discriminator network: 3 layers
        # Input: flattened image (256) + embedding (10) = 266
        self.model = nn.Sequential(
            nn.Linear(img_size * img_size + embed_dim, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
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

def create_models(noise_dim=64, num_classes=5, embed_dim=10, img_size=16):
    """
    Create Generator and Discriminator models
    
    Returns:
        generator, discriminator
    """
    generator = ConditionalGenerator(noise_dim, num_classes, embed_dim, img_size)
    discriminator = ConditionalDiscriminator(num_classes, embed_dim, img_size)
    
    return generator, discriminator

def print_model_info(generator, discriminator):
    """Print model architecture and parameter count"""
    print("=" * 60)
    print("CONDITIONAL GAN FOR HIRAGANA VOWELS")
    print("=" * 60)
    print(f"Classes: 5 (あ い う え お)")
    print(f"Output: 16x16 grayscale")
    print(f"Target FPGA: PYNQ-Z1 (Xilinx Zynq-7000)")
    print()
    print("Generator Architecture:")
    print(generator)
    print(f"Generator Parameters: {generator.count_parameters():,}")
    print()
    print("Discriminator Architecture:")
    print(discriminator)
    print(f"Discriminator Parameters: {discriminator.count_parameters():,}")
    print()
    total_params = generator.count_parameters() + discriminator.count_parameters()
    print(f"Total Parameters (Training): {total_params:,}")
    print(f"Inference Parameters (Generator only): {generator.count_parameters():,}")
    print()
    
    # Memory estimation (INT16 quantization)
    gen_memory_fp32 = generator.count_parameters() * 4 / 1024  # KB
    gen_memory_int16 = generator.count_parameters() * 2 / 1024  # KB
    print("Memory Requirements (Generator only):")
    print(f"  Float32: {gen_memory_fp32:.2f} KB")
    print(f"  INT16:   {gen_memory_int16:.2f} KB (50% reduction)")
    print("=" * 60)

if __name__ == "__main__":
    # Create models
    generator, discriminator = create_models()
    
    # Print info
    print_model_info(generator, discriminator)
    
    # Test forward pass
    print("\nTesting forward pass...")
    batch_size = 4
    noise = torch.randn(batch_size, 64)
    labels = torch.randint(0, 5, (batch_size,))
    
    # Generator
    fake_images = generator(noise, labels)
    print(f"Generated images shape: {fake_images.shape}")
    
    # Discriminator
    validity = discriminator(fake_images, labels)
    print(f"Discriminator output shape: {validity.shape}")
    print("\n✅ Model test passed!")
