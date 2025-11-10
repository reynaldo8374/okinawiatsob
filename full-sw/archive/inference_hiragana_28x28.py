"""
Inference script for Hiragana Vowel cGAN (28x28)
Generate hiragana vowel images from trained model
"""

import os
import argparse
import torch
from torchvision.utils import save_image
from cgan_model_28x28 import create_models

VOWEL_MAP = {
    'a': 0,
    'i': 1,
    'u': 2,
    'e': 3,
    'o': 4
}

def generate_vowel(generator, vowel_name, num_samples=1, device='cpu'):
    """Generate images for specific vowel"""
    if vowel_name not in VOWEL_MAP:
        raise ValueError(f"Unknown vowel: {vowel_name}. Use: a, i, u, e, o")
    
    vowel_idx = VOWEL_MAP[vowel_name]
    
    generator.eval()
    with torch.no_grad():
        z = torch.randn(num_samples, 64).to(device)
        labels = torch.full((num_samples,), vowel_idx).to(device)
        images = generator(z, labels)
    
    return images

def generate_all_vowels(generator, samples_per_vowel=5, device='cpu'):
    """Generate images for all vowels"""
    all_images = []
    
    generator.eval()
    with torch.no_grad():
        for vowel_idx in range(5):
            z = torch.randn(samples_per_vowel, 64).to(device)
            labels = torch.full((samples_per_vowel,), vowel_idx).to(device)
            images = generator(z, labels)
            all_images.append(images)
    
    return torch.cat(all_images, dim=0)

def main(args):
    # Setup device
    device = torch.device('cuda' if args.gpu and torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load model
    print(f"Loading model from: {args.weights}")
    generator, _ = create_models(noise_dim=64, num_classes=5, embed_dim=10, img_size=28, device=device)
    generator.load_state_dict(torch.load(args.weights, map_location=device))
    generator.eval()
    print("[OK] Model loaded")
    
    # Generate based on mode
    if args.mode == 'single':
        if not args.vowel:
            print("Error: --vowel required for single mode")
            print("Example: --mode single --vowel a")
            return
        
        print(f"\nGenerating {args.num_samples} samples of vowel '{args.vowel}'...")
        images = generate_vowel(generator, args.vowel, args.num_samples, device)
        
        output_path = args.output or f'generated_{args.vowel}_28x28.png'
        save_image(images, output_path, nrow=min(args.num_samples, 5), normalize=True)
        print(f"[OK] Saved: {output_path}")
    
    elif args.mode == 'all':
        print(f"\nGenerating {args.samples_per_vowel} samples per vowel...")
        images = generate_all_vowels(generator, args.samples_per_vowel, device)
        
        output_path = args.output or 'generated_all_vowels_28x28.png'
        save_image(images, output_path, nrow=args.samples_per_vowel, normalize=True)
        print(f"[OK] Saved: {output_path}")
        print("     Layout: 5 rows (a, i, u, e, o) x columns")
    
    elif args.mode == 'interactive':
        print("\n" + "=" * 60)
        print("INTERACTIVE MODE - Hiragana Vowel Generator (28x28)")
        print("=" * 60)
        print("Commands:")
        print("  a, i, u, e, o  - Generate single vowel")
        print("  all            - Generate all vowels")
        print("  quit           - Exit")
        print("=" * 60)
        
        counter = 0
        while True:
            try:
                cmd = input("\n> ").strip().lower()
                
                if cmd == 'quit':
                    print("Goodbye!")
                    break
                
                elif cmd in VOWEL_MAP:
                    counter += 1
                    images = generate_vowel(generator, cmd, 1, device)
                    output_path = f'generated_{cmd}_{counter:04d}_28x28.png'
                    save_image(images, output_path, normalize=True)
                    print(f"[OK] Generated: {output_path}")
                
                elif cmd == 'all':
                    counter += 1
                    images = generate_all_vowels(generator, 5, device)
                    output_path = f'generated_all_{counter:04d}_28x28.png'
                    save_image(images, output_path, nrow=5, normalize=True)
                    print(f"[OK] Generated: {output_path}")
                
                else:
                    print(f"Unknown command: {cmd}")
                    print("Use: a, i, u, e, o, all, or quit")
            
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Generate Hiragana Vowels (28x28)')
    
    parser.add_argument('--weights', type=str, default='weights_hiragana_28x28/generator_final.pth',
                        help='Path to generator weights')
    
    parser.add_argument('--mode', type=str, default='interactive',
                        choices=['single', 'all', 'interactive'],
                        help='Generation mode')
    
    parser.add_argument('--vowel', type=str, choices=['a', 'i', 'u', 'e', 'o'],
                        help='Vowel to generate (for single mode)')
    parser.add_argument('--num_samples', type=int, default=5,
                        help='Number of samples (for single mode)')
    parser.add_argument('--samples_per_vowel', type=int, default=5,
                        help='Samples per vowel (for all mode)')
    
    parser.add_argument('--output', type=str, default=None,
                        help='Output filename')
    
    parser.add_argument('--gpu', action='store_true',
                        help='Use GPU if available')
    
    args = parser.parse_args()
    
    main(args)
