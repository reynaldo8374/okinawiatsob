"""
Training script for Hiragana Vowel cGAN (28x28)
- GPU acceleration
- 5 vowel classes (a i u e o)
- Optimized for FPGA deployment
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import time

from cgan_model_28x28 import create_models, print_model_info
from dataset_kmnist import HiraganaVowelDataset

def train_cgan(args):
    """Train Conditional GAN"""
    
    # Check GPU
    device = torch.device('cuda' if args.gpu and torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    print("=" * 80)
    print("HIRAGANA VOWEL CONDITIONAL GAN TRAINING (28x28)")
    print("=" * 80)
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Output size: 28x28")
    print(f"Classes: 5 vowels (a i u e o)")
    print("=" * 80)
    
    # Create models
    generator, discriminator = create_models(
        noise_dim=64,
        num_classes=5,
        embed_dim=10,
        img_size=28,
        device=device
    )
    
    print_model_info(generator, discriminator)
    
    # Load dataset
    print("\nLoading dataset...")
    
    train_dataset = HiraganaVowelDataset(
        data_dir=os.path.join(args.data_dir, 'train'),
        img_size=28,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
    )
    
    test_dataset = HiraganaVowelDataset(
        data_dir=os.path.join(args.data_dir, 'test'),
        img_size=28,
        transform=transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )
    
    print(f"[OK] Dataset loaded: {len(train_dataset)} training samples")
    
    # Loss and optimizers
    adversarial_loss = nn.BCELoss()
    
    optimizer_G = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)
    
    # Training loop
    print("\nStarting training...")
    print("=" * 80)
    
    start_time = time.time()
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        
        g_losses = []
        d_losses = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for i, (real_imgs, labels) in enumerate(pbar):
            batch_size = real_imgs.size(0)
            
            # Move to device
            real_imgs = real_imgs.to(device)
            labels = labels.to(device)
            
            # Adversarial ground truths
            valid = torch.ones(batch_size, 1).to(device)
            fake = torch.zeros(batch_size, 1).to(device)
            
            # ---------------------
            #  Train Generator
            # ---------------------
            optimizer_G.zero_grad()
            
            # Sample noise and labels
            z = torch.randn(batch_size, 64).to(device)
            gen_labels = torch.randint(0, 5, (batch_size,)).to(device)
            
            # Generate fake images
            gen_imgs = generator(z, gen_labels)
            
            # Loss measures generator's ability to fool discriminator
            validity = discriminator(gen_imgs, gen_labels)
            g_loss = adversarial_loss(validity, valid)
            
            g_loss.backward()
            optimizer_G.step()
            
            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_D.zero_grad()
            
            # Loss for real images
            validity_real = discriminator(real_imgs, labels)
            d_real_loss = adversarial_loss(validity_real, valid)
            
            # Loss for fake images
            validity_fake = discriminator(gen_imgs.detach(), gen_labels)
            d_fake_loss = adversarial_loss(validity_fake, fake)
            
            # Total discriminator loss
            d_loss = (d_real_loss + d_fake_loss) / 2
            
            d_loss.backward()
            optimizer_D.step()
            
            # Store losses
            g_losses.append(g_loss.item())
            d_losses.append(d_loss.item())
            
            # Update progress bar
            pbar.set_postfix({
                'D_loss': f'{d_loss.item():.4f}',
                'G_loss': f'{g_loss.item():.4f}'
            })
        
        # Epoch summary
        epoch_time = time.time() - epoch_start
        avg_g_loss = sum(g_losses) / len(g_losses)
        avg_d_loss = sum(d_losses) / len(d_losses)
        
        print(f"\nEpoch {epoch+1}/{args.epochs} - Time: {epoch_time:.1f}s")
        print(f"  D_loss: {avg_d_loss:.4f} | G_loss: {avg_g_loss:.4f}")
        
        # Save samples
        if (epoch + 1) % args.sample_interval == 0:
            print(f"  Saving samples...")
            save_samples(generator, epoch + 1, args.sample_dir, device)
        
        # Save checkpoints
        if (epoch + 1) % args.checkpoint_interval == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'generator_state_dict': generator.state_dict(),
                'discriminator_state_dict': discriminator.state_dict(),
                'optimizer_G_state_dict': optimizer_G.state_dict(),
                'optimizer_D_state_dict': optimizer_D.state_dict(),
                'g_loss': avg_g_loss,
                'd_loss': avg_d_loss,
            }, checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")
    
    # Save final model
    final_path_g = os.path.join(args.output_dir, 'generator_final.pth')
    final_path_d = os.path.join(args.output_dir, 'discriminator_final.pth')
    
    torch.save(generator.state_dict(), final_path_g)
    torch.save(discriminator.state_dict(), final_path_d)
    
    total_time = time.time() - start_time
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Generator saved: {final_path_g}")
    print(f"Discriminator saved: {final_path_d}")
    print("=" * 80)

def save_samples(generator, epoch, output_dir, device):
    """Generate and save sample images for all vowels"""
    from torchvision.utils import save_image
    
    generator.eval()
    with torch.no_grad():
        # Generate 5 samples per vowel
        samples_per_vowel = 5
        all_samples = []
        
        for vowel_idx in range(5):
            z = torch.randn(samples_per_vowel, 64).to(device)
            labels = torch.full((samples_per_vowel,), vowel_idx).to(device)
            samples = generator(z, labels)
            all_samples.append(samples)
        
        # Concatenate all samples
        all_samples = torch.cat(all_samples, dim=0)
        
        # Save grid
        output_path = os.path.join(output_dir, f'samples_epoch_{epoch:04d}.png')
        save_image(all_samples, output_path, nrow=5, normalize=True)
    
    generator.train()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Hiragana Vowel cGAN (28x28)')
    
    parser.add_argument('--data_dir', type=str, default='../dataset/hiragana_vowels_28x28',
                        help='Path to dataset directory')
    parser.add_argument('--output_dir', type=str, default='weights_hiragana_28x28',
                        help='Output directory for model weights')
    parser.add_argument('--sample_dir', type=str, default='samples_hiragana_28x28',
                        help='Output directory for sample images')
    
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=0.0002,
                        help='Learning rate')
    
    parser.add_argument('--sample_interval', type=int, default=10,
                        help='Interval between saving samples')
    parser.add_argument('--checkpoint_interval', type=int, default=20,
                        help='Interval between saving checkpoints')
    
    parser.add_argument('--gpu', action='store_true',
                        help='Use GPU if available')
    
    args = parser.parse_args()
    
    print("\nConfiguration:")
    for arg in vars(args):
        print(f"  {arg}: {getattr(args, arg)}")
    print()
    
    train_cgan(args)
