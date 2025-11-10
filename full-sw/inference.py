"""
Inference Script for Trained Hiragana Generator
===============================================

Generate samples from trained WGAN-GP model.

Usage:
  python inference.py --weights weights/generator_final.pth --samples 10 --gpu

Arguments:
  --weights: Path to trained generator weights (.pth file)
  --samples: Number of samples per vowel class (default: 10)
  --noise_dim: Noise vector dimension (default: 64)
  --output: Output image path (default: generated_samples.png)
  --gpu: Use GPU if available

Output:
  Grid image (5 rows × N columns) showing generated hiragana vowels
  Row 0: あ (a)
  Row 1: い (i)
  Row 2: う (u)
  Row 3: え (e)
  Row 4: お (o)

Authors: LSI Contest 2025
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from model import ConditionalGenerator
import argparse

def generate_samples(generator, device, num_samples=10, noise_dim=64):
    """Generate samples for all 5 vowel classes"""
    generator.eval()
    
    # Create figure
    fig, axes = plt.subplots(5, num_samples, figsize=(num_samples*2, 10))
    fig.suptitle('Hiragana Vowel Generator (WGAN-GP, 28×28)', fontsize=16, fontweight='bold')
    
    vowel_names = ['あ (a)', 'い (i)', 'う (u)', 'え (e)', 'お (o)']
    
    with torch.no_grad():
        for class_idx in range(5):
            for sample_idx in range(num_samples):
                # Generate noise
                z = torch.randn(1, noise_dim).to(device)
                label = torch.tensor([class_idx]).to(device)
                
                # Generate image
                output = generator(z, label)
                img = output.view(28, 28).cpu().numpy()
                
                # Plot
                ax = axes[class_idx, sample_idx]
                ax.imshow(img, cmap='gray', vmin=-1, vmax=1)
                ax.axis('off')
                
                if sample_idx == 0:
                    ax.set_ylabel(vowel_names[class_idx], fontsize=12, rotation=0, 
                                 ha='right', va='center')
    
    plt.tight_layout()
    return fig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='weights/generator_final.pth')
    parser.add_argument('--samples', type=int, default=10)
    parser.add_argument('--noise_dim', type=int, default=64)
    parser.add_argument('--output', type=str, default='generated_samples.png')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    
    device = torch.device('cuda' if args.gpu and torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load generator
    generator = ConditionalGenerator(noise_dim=args.noise_dim, num_classes=5).to(device)
    generator.load_state_dict(torch.load(args.weights, map_location=device))
    print(f"Loaded weights from {args.weights}")
    
    # Generate samples
    print(f"Generating {args.samples} samples per vowel...")
    fig = generate_samples(generator, device, num_samples=args.samples, noise_dim=args.noise_dim)
    
    # Save
    fig.savefig(args.output, dpi=150, bbox_inches='tight')
    print(f"Saved to {args.output}")
    
    plt.show()

if __name__ == '__main__':
    main()
