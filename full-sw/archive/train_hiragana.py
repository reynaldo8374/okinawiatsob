"""
Training script for Hiragana Vowel Conditional GAN
Optimized for GPU training with CUDA support
Target: PYNQ-Z1 FPGA deployment

Features:
- 5 hiragana vowels: あ い う え お
- 16x16 output (optimized for FPGA)
- ~63K parameters (Generator)
- INT16 quantization ready
- GPU accelerated training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np
import os
from datetime import datetime
import argparse

from cgan_model_hiragana import ConditionalGenerator, ConditionalDiscriminator, print_model_info
from dataset_kmnist import HiraganaVowelDataset, create_dataloaders

def train_cgan(
    data_dir,
    epochs=200,
    batch_size=128,
    lr=0.0002,
    noise_dim=64,
    num_classes=5,
    embed_dim=10,
    img_size=16,
    save_interval=20,
    sample_interval=10,
    device='cuda'
):
    """
    Train Conditional GAN for Hiragana Vowels
    """
    # Create output directories
    os.makedirs('weights_hiragana', exist_ok=True)
    os.makedirs('samples_hiragana', exist_ok=True)
    
    print("=" * 80)
    print("HIRAGANA VOWEL CONDITIONAL GAN TRAINING")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {lr}")
    print(f"Output size: {img_size}x{img_size}")
    print(f"Classes: {num_classes} vowels (あ い う え お)")
    print("=" * 80)
    
    # Initialize models
    generator = ConditionalGenerator(noise_dim, num_classes, embed_dim, img_size).to(device)
    discriminator = ConditionalDiscriminator(num_classes, embed_dim, img_size).to(device)
    
    # Print model info
    print_model_info(generator, discriminator)
    
    # Loss function
    criterion = nn.BCELoss()
    
    # Optimizers
    optimizer_G = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    
    # Load dataset
    print("\n📥 Loading dataset...")
    try:
        train_loader, test_loader = create_dataloaders(
            data_dir, 
            batch_size=batch_size, 
            img_size=img_size,
            num_workers=4
        )
        print(f"✅ Dataset loaded: {len(train_loader.dataset)} training samples")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print("\n⚠️  Cannot proceed without dataset!")
        return
    
    # Fixed noise for visualization
    fixed_noise = torch.randn(num_classes, noise_dim).to(device)
    fixed_labels = torch.arange(num_classes).to(device)
    
    # Training history
    g_losses = []
    d_losses = []
    
    print("\n🚀 Starting training...")
    print("=" * 80)
    
    for epoch in range(epochs):
        epoch_g_loss = 0
        epoch_d_loss = 0
        num_batches = 0
        
        for i, (real_images, labels) in enumerate(train_loader):
            batch_size_actual = real_images.size(0)
            
            # Move to device
            real_images = real_images.to(device)
            labels = labels.to(device)
            
            # Real and fake labels
            real_labels = torch.ones(batch_size_actual, 1).to(device)
            fake_labels = torch.zeros(batch_size_actual, 1).to(device)
            
            # ---------------------
            # Train Discriminator
            # ---------------------
            optimizer_D.zero_grad()
            
            # Real images
            real_validity = discriminator(real_images, labels)
            d_real_loss = criterion(real_validity, real_labels)
            
            # Fake images
            noise = torch.randn(batch_size_actual, noise_dim).to(device)
            fake_images = generator(noise, labels)
            fake_validity = discriminator(fake_images.detach(), labels)
            d_fake_loss = criterion(fake_validity, fake_labels)
            
            # Total discriminator loss
            d_loss = (d_real_loss + d_fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()
            
            # -----------------
            # Train Generator
            # -----------------
            optimizer_G.zero_grad()
            
            # Generate fake images
            fake_validity = discriminator(fake_images, labels)
            g_loss = criterion(fake_validity, real_labels)
            
            g_loss.backward()
            optimizer_G.step()
            
            # Track losses
            epoch_g_loss += g_loss.item()
            epoch_d_loss += d_loss.item()
            num_batches += 1
        
        # Average losses for epoch
        avg_g_loss = epoch_g_loss / num_batches
        avg_d_loss = epoch_d_loss / num_batches
        g_losses.append(avg_g_loss)
        d_losses.append(avg_d_loss)
        
        # Print progress
        print(f"Epoch [{epoch+1}/{epochs}] | "
              f"G Loss: {avg_g_loss:.4f} | "
              f"D Loss: {avg_d_loss:.4f}")
        
        # Save sample images
        if (epoch + 1) % sample_interval == 0:
            with torch.no_grad():
                generator.eval()
                fake_images = generator(fixed_noise, fixed_labels)
                generator.train()
                
                # Create grid
                grid = vutils.make_grid(fake_images, nrow=num_classes, normalize=True, padding=2)
                
                # Save image
                plt.figure(figsize=(10, 3))
                plt.imshow(np.transpose(grid.cpu(), (1, 2, 0)), cmap='gray')
                plt.axis('off')
                plt.title(f'Epoch {epoch+1} - Vowels: あ い う え お')
                plt.tight_layout()
                plt.savefig(f'samples_hiragana/epoch_{epoch+1:03d}.png', dpi=150, bbox_inches='tight')
                plt.close()
        
        # Save checkpoint
        if (epoch + 1) % save_interval == 0:
            checkpoint = {
                'epoch': epoch + 1,
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'optimizer_G_state_dict': optimizer_G.state_dict(),
                'optimizer_D_state_dict': optimizer_D.state_dict(),
                'g_loss': avg_g_loss,
                'd_loss': avg_d_loss,
            }
            torch.save(checkpoint, f'weights_hiragana/checkpoint_epoch_{epoch+1:03d}.pth')
            print(f"💾 Saved checkpoint at epoch {epoch+1}")
    
    # Final save
    print("\n✅ Training complete!")
    torch.save(generator.state_dict(), 'weights_hiragana/generator_final.pth')
    torch.save(discriminator.state_dict(), 'weights_hiragana/discriminator_final.pth')
    print("💾 Saved final models")
    
    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(g_losses, label='Generator Loss')
    plt.plot(d_losses, label='Discriminator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Curves')
    plt.legend()
    plt.grid(True)
    plt.savefig('samples_hiragana/training_curves.png', dpi=150)
    plt.close()
    print("📊 Saved training curves")
    
    print("\n" + "=" * 80)
    print("TRAINING SUMMARY")
    print("=" * 80)
    print(f"Total epochs: {epochs}")
    print(f"Final G Loss: {g_losses[-1]:.4f}")
    print(f"Final D Loss: {d_losses[-1]:.4f}")
    print(f"Models saved to: weights_hiragana/")
    print(f"Samples saved to: samples_hiragana/")
    print("=" * 80)

def main():
    parser = argparse.ArgumentParser(description='Train Hiragana Vowel Conditional GAN')
    parser.add_argument('--data_dir', type=str, default='../dataset/hiragana_vowels',
                        help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=0.0002,
                        help='Learning rate')
    parser.add_argument('--gpu', action='store_true',
                        help='Use GPU for training')
    parser.add_argument('--save_interval', type=int, default=20,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--sample_interval', type=int, default=10,
                        help='Generate samples every N epochs')
    
    args = parser.parse_args()
    
    # Check GPU availability
    if args.gpu and torch.cuda.is_available():
        device = 'cuda'
        print(f"🎮 GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        device = 'cpu'
        if args.gpu:
            print("⚠️  GPU requested but not available, using CPU")
    
    # Train
    train_cgan(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        save_interval=args.save_interval,
        sample_interval=args.sample_interval,
        device=device
    )

if __name__ == "__main__":
    main()
