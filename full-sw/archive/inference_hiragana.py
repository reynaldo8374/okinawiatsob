"""
Inference script for Hiragana Vowel Conditional GAN
Generate hiragana vowel images from trained model

Usage:
    # Generate single vowel
    python inference_hiragana.py --vowel a --output generated_a.png
    
    # Generate all vowels
    python inference_hiragana.py --all --output generated_vowels.png
    
    # Interactive mode
    python inference_hiragana.py --interactive
"""

import torch
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import numpy as np
import argparse
from PIL import Image

from cgan_model_hiragana import ConditionalGenerator

# Vowel mapping
VOWELS = {
    'a': (0, 'あ'),
    'i': (1, 'い'),
    'u': (2, 'う'),
    'e': (3, 'え'),
    'o': (4, 'お')
}

def load_generator(weights_path='weights_hiragana/generator_final.pth', device='cpu'):
    """Load trained generator"""
    generator = ConditionalGenerator(
        noise_dim=64,
        num_classes=5,
        embed_dim=10,
        img_size=16
    ).to(device)
    
    generator.load_state_dict(torch.load(weights_path, map_location=device))
    generator.eval()
    
    return generator

def generate_vowel(generator, vowel_char, num_samples=1, device='cpu'):
    """
    Generate hiragana vowel images
    
    Args:
        generator: Trained generator model
        vowel_char: Vowel character ('a', 'i', 'u', 'e', 'o')
        num_samples: Number of samples to generate
        device: Device to use
    
    Returns:
        Generated images (tensor)
    """
    if vowel_char not in VOWELS:
        raise ValueError(f"Invalid vowel: {vowel_char}. Must be one of: {list(VOWELS.keys())}")
    
    vowel_idx, vowel_name = VOWELS[vowel_char]
    
    with torch.no_grad():
        # Generate random noise
        noise = torch.randn(num_samples, 64).to(device)
        
        # Create labels
        labels = torch.full((num_samples,), vowel_idx, dtype=torch.long).to(device)
        
        # Generate images
        fake_images = generator(noise, labels)
    
    return fake_images, vowel_name

def generate_all_vowels(generator, num_samples_per_vowel=1, device='cpu'):
    """
    Generate all 5 hiragana vowels
    
    Returns:
        images, vowel_names
    """
    all_images = []
    vowel_names = []
    
    for vowel_char in ['a', 'i', 'u', 'e', 'o']:
        images, vowel_name = generate_vowel(generator, vowel_char, num_samples_per_vowel, device)
        all_images.append(images)
        vowel_names.append(vowel_name)
    
    # Concatenate all images
    all_images = torch.cat(all_images, dim=0)
    
    return all_images, vowel_names

def save_image(images, output_path, vowel_names=None, nrow=5):
    """Save generated images to file"""
    # Create grid
    grid = vutils.make_grid(images, nrow=nrow, normalize=True, padding=2)
    
    # Convert to numpy
    grid_np = grid.cpu().numpy()
    grid_np = np.transpose(grid_np, (1, 2, 0))
    
    # Plot
    plt.figure(figsize=(12, 3))
    plt.imshow(grid_np, cmap='gray')
    plt.axis('off')
    
    # Add vowel labels if provided
    if vowel_names:
        plt.title('Hiragana Vowels: ' + '  '.join(vowel_names), fontsize=16)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved image to: {output_path}")

def interactive_mode(generator, device='cpu'):
    """Interactive generation mode"""
    print("\n" + "=" * 60)
    print("INTERACTIVE HIRAGANA VOWEL GENERATOR")
    print("=" * 60)
    print("Commands:")
    print("  a, i, u, e, o  - Generate specific vowel")
    print("  all            - Generate all vowels")
    print("  quit           - Exit")
    print("=" * 60)
    
    while True:
        try:
            command = input("\nEnter command: ").strip().lower()
            
            if command == 'quit':
                print("👋 Goodbye!")
                break
            
            elif command == 'all':
                print("Generating all vowels...")
                images, vowel_names = generate_all_vowels(generator, device=device)
                save_image(images, 'generated_all_vowels.png', vowel_names, nrow=5)
            
            elif command in VOWELS:
                vowel_name = VOWELS[command][1]
                print(f"Generating vowel: {vowel_name}")
                images, _ = generate_vowel(generator, command, num_samples=1, device=device)
                save_image(images, f'generated_{vowel_name}.png', [vowel_name], nrow=1)
            
            else:
                print(f"❌ Unknown command: {command}")
                print("   Valid commands: a, i, u, e, o, all, quit")
        
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def main():
    parser = argparse.ArgumentParser(description='Generate Hiragana Vowels with Conditional GAN')
    parser.add_argument('--weights', type=str, default='weights_hiragana/generator_final.pth',
                        help='Path to generator weights')
    parser.add_argument('--vowel', type=str, choices=['a', 'i', 'u', 'e', 'o'],
                        help='Generate specific vowel')
    parser.add_argument('--all', action='store_true',
                        help='Generate all vowels')
    parser.add_argument('--num_samples', type=int, default=1,
                        help='Number of samples per vowel')
    parser.add_argument('--output', type=str, default='generated.png',
                        help='Output image path')
    parser.add_argument('--interactive', action='store_true',
                        help='Interactive mode')
    parser.add_argument('--gpu', action='store_true',
                        help='Use GPU')
    
    args = parser.parse_args()
    
    # Setup device
    device = 'cuda' if args.gpu and torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load generator
    print(f"Loading generator from: {args.weights}")
    try:
        generator = load_generator(args.weights, device)
        print("✅ Generator loaded successfully")
    except FileNotFoundError:
        print(f"❌ Weights file not found: {args.weights}")
        print("Please train the model first using train_hiragana.py")
        return
    except Exception as e:
        print(f"❌ Error loading generator: {e}")
        return
    
    # Generate images
    if args.interactive:
        interactive_mode(generator, device)
    
    elif args.all:
        print("Generating all hiragana vowels...")
        images, vowel_names = generate_all_vowels(generator, args.num_samples, device)
        save_image(images, args.output, vowel_names, nrow=5)
    
    elif args.vowel:
        vowel_name = VOWELS[args.vowel][1]
        print(f"Generating vowel: {vowel_name}")
        images, _ = generate_vowel(generator, args.vowel, args.num_samples, device)
        save_image(images, args.output, [vowel_name], nrow=args.num_samples)
    
    else:
        print("❌ Please specify --vowel, --all, or --interactive")
        parser.print_help()

if __name__ == "__main__":
    main()
