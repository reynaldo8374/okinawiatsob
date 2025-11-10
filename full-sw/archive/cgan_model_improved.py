"""
IMPROVED Conditional GAN for Hiragana Vowels (28x28)
- Deeper architecture (4 layers)
- BatchNorm for stability
- LeakyReLU for better gradients
"""

import torch
import torch.nn as nn

class ImprovedGenerator(nn.Module):
    def __init__(self, noise_dim=100, num_classes=5, embed_dim=10, img_size=28):
        super(ImprovedGenerator, self).__init__()
        self.noise_dim = noise_dim
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.img_size = img_size
        
        # Label embedding
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        
        # Deeper generator with BatchNorm
        self.model = nn.Sequential(
            nn.Linear(noise_dim + embed_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(0.2),
            
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            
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
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class ImprovedDiscriminator(nn.Module):
    def __init__(self, num_classes=5, embed_dim=10, img_size=28):
        super(ImprovedDiscriminator, self).__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.img_size = img_size
        
        # Label embedding
        self.label_embedding = nn.Embedding(num_classes, embed_dim)
        
        # Deeper discriminator with Dropout
        self.model = nn.Sequential(
            nn.Linear(img_size * img_size + embed_dim, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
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
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_models(noise_dim=100, num_classes=5, embed_dim=10, img_size=28, device='cpu'):
    generator = ImprovedGenerator(noise_dim, num_classes, embed_dim, img_size).to(device)
    discriminator = ImprovedDiscriminator(num_classes, embed_dim, img_size).to(device)
    return generator, discriminator

def print_model_info(generator, discriminator):
    print("=" * 60)
    print("IMPROVED CONDITIONAL GAN (28x28)")
    print("=" * 60)
    print(f"Classes: {generator.num_classes} vowels")
    print(f"Noise dim: {generator.noise_dim}")
    print(f"Output: {generator.img_size}x{generator.img_size}")
    print()
    
    print("Generator:")
    print(generator)
    gen_params = generator.count_parameters()
    print(f"Parameters: {gen_params:,}")
    print()
    
    print("Discriminator:")
    print(discriminator)
    disc_params = discriminator.count_parameters()
    print(f"Parameters: {disc_params:,}")
    print()
    
    print(f"Total: {gen_params + disc_params:,}")
    print("=" * 60)

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}\n")
    
    generator, discriminator = create_models(device=device)
    print_model_info(generator, discriminator)
    
    # Test
    batch = 4
    noise = torch.randn(batch, 100).to(device)
    labels = torch.randint(0, 5, (batch,)).to(device)
    
    with torch.no_grad():
        imgs = generator(noise, labels)
    
    print(f"\nTest output: {imgs.shape}")
    print("Model ready!")
