"""
Wasserstein GAN with Gradient Penalty (WGAN-GP) Training Script
===============================================================
For Hiragana Vowel Generation

Training Strategy:
- Wasserstein loss with gradient penalty (more stable than vanilla GAN)
- Critic trained 5x per generator update
- RMSprop optimizer (recommended for WGAN)
- No sigmoid in critic (Wasserstein distance)

Hyperparameters:
- Learning rate: 5e-5
- Batch size: 64
- Critic iterations: 5
- Lambda GP: 10.0
- Noise dimension: 64

Usage:
  python train.py --data_dir ../dataset/hiragana_vowels_28x28 --epochs 300 --gpu

Output:
  - weights/generator_final.pth
  - weights/critic_final.pth
  - samples/epoch_*.png (every 10 epochs)
  - weights/checkpoint_epoch_*.pth (every 50 epochs)

Authors: LSI Contest 2025
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import argparse
import os
from pathlib import Path
import time

from model import ConditionalGenerator, ConditionalDiscriminator

def compute_gradient_penalty(D, real_samples, fake_samples, labels):
    """Calculates the gradient penalty loss for WGAN GP"""
    device = real_samples.device
    batch_size = real_samples.size(0)
    
    # Ensure both have the same shape
    if fake_samples.dim() > 2:
        fake_samples = fake_samples.view(batch_size, -1)
    if real_samples.dim() > 2:
        real_samples = real_samples.view(batch_size, -1)
    
    # Random weight for interpolation
    alpha = torch.rand(batch_size, 1).to(device)
    
    # Get interpolates
    interpolates = alpha * real_samples + (1 - alpha) * fake_samples
    interpolates = interpolates.requires_grad_(True)
    
    d_interpolates = D(interpolates, labels)
    fake = torch.ones(real_samples.size(0), 1).to(device)
    
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    
    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty

def train_wgan(args):
    device = torch.device('cuda' if args.gpu and torch.cuda.is_available() else 'cpu')
    
    print("\n" + "="*80)
    print("HIRAGANA VOWEL GENERATOR - WGAN-GP TRAINING")
    print("="*80)
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Critic iterations: {args.n_critic}")
    print(f"Lambda GP: {args.lambda_gp}")
    print(f"Output size: 28×28 pixels")
    print(f"Classes: 5 vowels (あ い う え お)")
    print("="*80 + "\n")
    
    # Load dataset
    transform = transforms.Compose([
        transforms.Grayscale(),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    train_dataset = datasets.ImageFolder(
        root=os.path.join(args.data_dir, 'train'),
        transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    
    print(f"[OK] Dataset loaded: {len(train_dataset)} training samples\n")
    
    # Models
    generator = ConditionalGenerator(noise_dim=args.noise_dim, num_classes=5).to(device)
    critic = ConditionalDiscriminator(num_classes=5).to(device)
    
    # Remove sigmoid from critic (WGAN doesn't use it)
    critic.model = nn.Sequential(*list(critic.model.children())[:-1])
    
    print(f"Generator Parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Critic Parameters: {sum(p.numel() for p in critic.parameters()):,}\n")
    
    # Optimizers - use RMSprop for WGAN
    optimizer_G = optim.RMSprop(generator.parameters(), lr=args.lr)
    optimizer_C = optim.RMSprop(critic.parameters(), lr=args.lr)
    
    # Training
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.sample_dir, exist_ok=True)
    
    print("Starting training...")
    print("="*80)
    
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        
        c_losses = []
        g_losses = []
        
        for i, (real_imgs, labels) in enumerate(progress_bar):
            batch_size = real_imgs.size(0)
            real_imgs = real_imgs.view(batch_size, -1).to(device)
            labels = labels.to(device)
            
            # Train Critic
            for _ in range(args.n_critic):
                optimizer_C.zero_grad()
                
                # Real images
                real_validity = critic(real_imgs, labels)
                
                # Fake images
                z = torch.randn(batch_size, args.noise_dim).to(device)
                fake_imgs = generator(z, labels)
                fake_validity = critic(fake_imgs.detach(), labels)
                
                # Gradient penalty
                gradient_penalty = compute_gradient_penalty(critic, real_imgs, fake_imgs.detach(), labels)
                
                # Wasserstein loss
                c_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + args.lambda_gp * gradient_penalty
                c_loss.backward()
                optimizer_C.step()
            
            c_losses.append(c_loss.item())
            
            # Train Generator
            optimizer_G.zero_grad()
            
            z = torch.randn(batch_size, args.noise_dim).to(device)
            gen_imgs = generator(z, labels)
            fake_validity = critic(gen_imgs, labels)
            
            g_loss = -torch.mean(fake_validity)
            g_loss.backward()
            optimizer_G.step()
            
            g_losses.append(g_loss.item())
            
            progress_bar.set_postfix({
                'C_loss': f'{c_loss.item():.4f}',
                'G_loss': f'{g_loss.item():.4f}'
            })
        
        epoch_time = time.time() - epoch_start
        avg_c_loss = sum(c_losses) / len(c_losses)
        avg_g_loss = sum(g_losses) / len(g_losses)
        
        print(f"\nEpoch {epoch}/{args.epochs} - Time: {epoch_time:.1f}s")
        print(f"  C_loss: {avg_c_loss:.4f} | G_loss: {avg_g_loss:.4f}")
        
        # Save samples
        if epoch % args.sample_interval == 0:
            print("  Saving samples...")
            generator.eval()
            with torch.no_grad():
                sample_labels = torch.arange(0, 5).repeat(10).to(device)
                z = torch.randn(50, args.noise_dim).to(device)
                gen_imgs = generator(z, sample_labels)
                gen_imgs = gen_imgs.view(50, 1, 28, 28)
                
                import torchvision.utils as vutils
                vutils.save_image(
                    gen_imgs, 
                    os.path.join(args.sample_dir, f'epoch_{epoch}.png'),
                    nrow=10, normalize=True
                )
            generator.train()
        
        # Save checkpoint
        if epoch % args.checkpoint_interval == 0:
            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch}.pth')
            torch.save({
                'epoch': epoch,
                'generator_state_dict': generator.state_dict(),
                'critic_state_dict': critic.state_dict(),
                'optimizer_G_state_dict': optimizer_G.state_dict(),
                'optimizer_C_state_dict': optimizer_C.state_dict(),
            }, checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")
    
    # Save final
    print("\n" + "="*80)
    print("Training completed!")
    torch.save(generator.state_dict(), os.path.join(args.output_dir, 'generator_final.pth'))
    torch.save(critic.state_dict(), os.path.join(args.output_dir, 'critic_final.pth'))
    print(f"Models saved to {args.output_dir}/")
    print("="*80)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train WGAN-GP for Hiragana Vowels')
    parser.add_argument('--data_dir', type=str, default='../dataset/hiragana_vowels_28x28')
    parser.add_argument('--output_dir', type=str, default='weights')
    parser.add_argument('--sample_dir', type=str, default='samples')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.00005)
    parser.add_argument('--noise_dim', type=int, default=64)
    parser.add_argument('--n_critic', type=int, default=5, help='Number of critic iterations per generator iteration')
    parser.add_argument('--lambda_gp', type=float, default=10, help='Gradient penalty lambda')
    parser.add_argument('--sample_interval', type=int, default=10)
    parser.add_argument('--checkpoint_interval', type=int, default=50)
    parser.add_argument('--gpu', action='store_true')
    
    args = parser.parse_args()
    train_wgan(args)
