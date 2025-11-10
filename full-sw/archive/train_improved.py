"""Improved training for Hiragana cGAN - clean version"""""""""

import os, argparse, torch, torch.nn as nn, torch.optim as optim, time

from torch.utils.data import DataLoaderIMPROVED Training for Hiragana cGANTraining Script dengan Improved Model

from torchvision import transforms, utils as vutils

from tqdm import tqdm- Lower learning rate (0.0001)Focus: Higher quality sprites dengan architecture yang tetap FPGA-friendly

from cgan_model_improved import create_models, print_model_info

from dataset_kmnist import HiraganaVowelDataset- Label smoothing"""



def train(args):- Gradient clipping

    device = torch.device('cuda' if args.gpu and torch.cuda.is_available() else 'cpu')

    print(f"Device: {device}\nEpochs: {args.epochs}\nBatch: {args.batch_size}\nLR: {args.lr}\n")"""import torch

    

    generator, discriminator = create_models(args.noise_dim, 5, 10, 28, device)import torch.optim

    print_model_info(generator, discriminator)

    import osfrom torch.utils.data import DataLoader

    train_dataset = HiraganaVowelDataset(

        os.path.join(args.data_dir, 'train'), 28,import argparseimport numpy as np

        transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

    )import torchimport matplotlib.pyplot as plt

    train_loader = DataLoader(train_dataset, args.batch_size, shuffle=True, num_workers=0)

    print(f"Dataset: {len(train_dataset)} samples\n")import torch.nn as nnimport os

    

    criterion = nn.BCELoss()import torch.optim as optimimport argparse

    opt_G = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    opt_D = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))from torch.utils.data import DataLoader

    

    os.makedirs(args.output_dir, exist_ok=True)from torchvision import transformsfrom gan_model_improved import ImprovedGenerator, ImprovedDiscriminator, weights_init

    os.makedirs(args.sample_dir, exist_ok=True)

    from tqdm import tqdmfrom dataset_loader_sprites import SpriteDataset

    print("Training started...")

    start = time.time()import time

    

    for epoch in range(args.epochs):

        g_losses, d_losses = [], []

        from cgan_model_improved import create_models, print_model_infoclass ImprovedTrainer:

        for real_imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):

            bs = real_imgs.size(0)from dataset_kmnist import HiraganaVowelDataset    def __init__(self, latent_dim=64, lr=0.0001, device='cuda'):

            real_imgs, labels = real_imgs.to(device), labels.to(device)

                    self.latent_dim = latent_dim

            valid = torch.ones(bs, 1).to(device) * 0.9

            fake = torch.ones(bs, 1).to(device) * 0.1def train_cgan(args):        self.device = device if torch.cuda.is_available() else 'cpu'

            

            # Train Generator    device = torch.device('cuda' if args.gpu and torch.cuda.is_available() else 'cpu')        print(f"Using device: {self.device}")

            opt_G.zero_grad()

            z = torch.randn(bs, args.noise_dim).to(device)            

            gen_labels = torch.randint(0, 5, (bs,)).to(device)

            gen_imgs = generator(z, gen_labels)    if device.type == 'cuda':        # Improved models

            g_loss = criterion(discriminator(gen_imgs, gen_labels), torch.ones(bs, 1).to(device))

            g_loss.backward()        print(f"GPU: {torch.cuda.get_device_name(0)}")        self.generator = ImprovedGenerator(latent_dim=latent_dim, hidden_dim=256).to(self.device)

            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)

            opt_G.step()        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")        self.discriminator = ImprovedDiscriminator(hidden_dim=256).to(self.device)

            

            # Train Discriminator            

            opt_D.zero_grad()

            d_real = criterion(discriminator(real_imgs, labels), valid)    print("=" * 80)        self.generator.apply(weights_init)

            d_fake = criterion(discriminator(gen_imgs.detach(), gen_labels), fake)

            d_loss = (d_real + d_fake) / 2    print("IMPROVED HIRAGANA VOWEL cGAN TRAINING")        self.discriminator.apply(weights_init)

            d_loss.backward()

            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)    print("=" * 80)        

            opt_D.step()

                print(f"Device: {device}")        # Loss

            g_losses.append(g_loss.item())

            d_losses.append(d_loss.item())    print(f"Epochs: {args.epochs}")        self.criterion = torch.nn.BCELoss()

        

        avg_g = sum(g_losses) / len(g_losses)    print(f"Batch: {args.batch_size}")        

        avg_d = sum(d_losses) / len(d_losses)

        print(f"Epoch {epoch+1}: D={avg_d:.4f}, G={avg_g:.4f}")    print(f"LR: {args.lr}")        # Optimizers dengan learning rate lebih rendah untuk stability

        

        if (epoch + 1) % args.sample_interval == 0:    print(f"Noise dim: {args.noise_dim}")        self.optimizer_G = torch.optim.Adam(self.generator.parameters(), lr=lr, betas=(0.5, 0.999))

            generator.eval()

            with torch.no_grad():    print("=" * 80)

                samples = []    

                for v in range(5):    # Create models

                    z = torch.randn(5, args.noise_dim).to(device)    generator, discriminator = create_models(

                    l = torch.full((5,), v).to(device)        noise_dim=args.noise_dim,

                    samples.append(generator(z, l))        num_classes=5,

                vutils.save_image(        embed_dim=10,

                    torch.cat(samples),         img_size=28,

                    f"{args.sample_dir}/epoch_{epoch+1:04d}.png",         device=device

                    nrow=5, normalize=True    )

                )

            generator.train()            """Train one epoch"""

        

        if (epoch + 1) % args.checkpoint_interval == 0:    print_model_info(generator, discriminator)        g_losses = []

            torch.save({

                'epoch': epoch+1, 'g': generator.state_dict(), 'd': discriminator.state_dict(),            d_losses = []

                'opt_g': opt_G.state_dict(), 'opt_d': opt_D.state_dict()

            }, f"{args.output_dir}/ckpt_{epoch+1}.pth")    # Dataset        d_real_accs = []

    

    torch.save(generator.state_dict(), f"{args.output_dir}/generator_final.pth")    print("\nLoading dataset...")        d_fake_accs = []

    torch.save(discriminator.state_dict(), f"{args.output_dir}/discriminator_final.pth")

    print(f"\nDone in {(time.time()-start)/60:.1f}min")    train_dataset = HiraganaVowelDataset(        



if __name__ == "__main__":        data_dir=os.path.join(args.data_dir, 'train'),        for real_imgs in dataloader:

    p = argparse.ArgumentParser()

    p.add_argument('--data_dir', default='../dataset/hiragana_vowels_28x28')        img_size=28,            batch_size = real_imgs.size(0)

    p.add_argument('--output_dir', default='weights_improved')

    p.add_argument('--sample_dir', default='samples_improved')        transform=transforms.Compose([            real_imgs = real_imgs.to(self.device)

    p.add_argument('--epochs', type=int, default=300)

    p.add_argument('--batch_size', type=int, default=64)            transforms.ToTensor(),            real_imgs_flat = real_imgs.view(batch_size, -1)

    p.add_argument('--lr', type=float, default=0.0001)

    p.add_argument('--noise_dim', type=int, default=100)            transforms.Normalize([0.5], [0.5])            

    p.add_argument('--sample_interval', type=int, default=10)

    p.add_argument('--checkpoint_interval', type=int, default=50)        ])            real_labels = torch.ones(batch_size, 1).to(self.device)

    p.add_argument('--gpu', action='store_true')

    train(p.parse_args())    )            fake_labels = torch.zeros(batch_size, 1).to(self.device)


                

    train_loader = DataLoader(            # Train Discriminator

        train_dataset,            self.optimizer_D.zero_grad()

        batch_size=args.batch_size,            

        shuffle=True,            real_validity = self.discriminator(real_imgs_flat)

        num_workers=0            d_real_loss = self.criterion(real_validity, real_labels)

    )            

                z = torch.randn(batch_size, self.latent_dim).to(self.device)

    print(f"[OK] {len(train_dataset)} training samples")            fake_imgs = self.generator(z)

                fake_validity = self.discriminator(fake_imgs.detach())

    # Loss with label smoothing            d_fake_loss = self.criterion(fake_validity, fake_labels)

    adversarial_loss = nn.BCELoss()            

                d_loss = (d_real_loss + d_fake_loss) / 2

    # Optimizers with lower LR            d_loss.backward()

    optimizer_G = optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))            self.optimizer_D.step()

    optimizer_D = optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))            

                # Train Generator

    # Output dirs            self.optimizer_G.zero_grad()

    os.makedirs(args.output_dir, exist_ok=True)            

    os.makedirs(args.sample_dir, exist_ok=True)            z = torch.randn(batch_size, self.latent_dim).to(self.device)

                gen_imgs = self.generator(z)

    print("\nStarting training...")            validity = self.discriminator(gen_imgs)

    print("=" * 80)            g_loss = self.criterion(validity, real_labels)

                

    start_time = time.time()            g_loss.backward()

                self.optimizer_G.step()

    for epoch in range(args.epochs):            

        epoch_start = time.time()            # Metrics

                    d_real_acc = (real_validity > 0.5).float().mean().item()

        g_losses = []            d_fake_acc = (fake_validity < 0.5).float().mean().item()

        d_losses = []            

                    g_losses.append(g_loss.item())

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")            d_losses.append(d_loss.item())

                    d_real_accs.append(d_real_acc)

        for i, (real_imgs, labels) in enumerate(pbar):            d_fake_accs.append(d_fake_acc)

            batch_size = real_imgs.size(0)        

                    return {

            real_imgs = real_imgs.to(device)            'g_loss': np.mean(g_losses),

            labels = labels.to(device)            'd_loss': np.mean(d_losses),

                        'd_real_acc': np.mean(d_real_accs),

            # Label smoothing: real=0.9, fake=0.1            'd_fake_acc': np.mean(d_fake_accs)

            valid = torch.ones(batch_size, 1).to(device) * 0.9        }

            fake = torch.ones(batch_size, 1).to(device) * 0.1    

                def train(self, dataloader, epochs=300, save_interval=20, output_dir='../weights'):

            # ---------------------        """Full training loop"""

            #  Train Generator        os.makedirs(output_dir, exist_ok=True)

            # ---------------------        os.makedirs(f"{output_dir}/samples", exist_ok=True)

            optimizer_G.zero_grad()        

                    print(f"Starting training for {epochs} epochs...")

            z = torch.randn(batch_size, args.noise_dim).to(device)        print("-" * 60)

            gen_labels = torch.randint(0, 5, (batch_size,)).to(device)        

                    for epoch in range(epochs):

            gen_imgs = generator(z, gen_labels)            metrics = self.train_epoch(dataloader)

                        

            validity = discriminator(gen_imgs, gen_labels)            self.history['g_loss'].append(metrics['g_loss'])

            g_loss = adversarial_loss(validity, torch.ones_like(validity))            self.history['d_loss'].append(metrics['d_loss'])

                        self.history['d_real_acc'].append(metrics['d_real_acc'])

            g_loss.backward()            self.history['d_fake_acc'].append(metrics['d_fake_acc'])

            torch.nn.utils.clip_grad_norm_(generator.parameters(), 1.0)            

            optimizer_G.step()            if (epoch + 1) % 10 == 0 or epoch == 0:

                            print(f"Epoch [{epoch+1}/{epochs}]")

            # ---------------------                print(f"  G Loss: {metrics['g_loss']:.4f} | D Loss: {metrics['d_loss']:.4f}")

            #  Train Discriminator                print(f"  D Real Acc: {metrics['d_real_acc']:.3f} | D Fake Acc: {metrics['d_fake_acc']:.3f}")

            # ---------------------            

            optimizer_D.zero_grad()            if (epoch + 1) % save_interval == 0:

                            self.save_generated_samples(epoch + 1, output_dir)

            validity_real = discriminator(real_imgs, labels)                self.save_model(epoch + 1, output_dir)

            d_real_loss = adversarial_loss(validity_real, valid)        

                    print("-" * 60)

            validity_fake = discriminator(gen_imgs.detach(), gen_labels)        print("Training completed!")

            d_fake_loss = adversarial_loss(validity_fake, fake)        

                    self.save_model('final', output_dir)

            d_loss = (d_real_loss + d_fake_loss) / 2        self.plot_training_history(output_dir)

                

            d_loss.backward()    def save_generated_samples(self, epoch, output_dir, num_samples=16):

            torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0)        """Save sample images"""

            optimizer_D.step()        self.generator.eval()

                    

            g_losses.append(g_loss.item())        with torch.no_grad():

            d_losses.append(d_loss.item())            z = torch.randn(num_samples, self.latent_dim).to(self.device)

                        gen_imgs = self.generator.generate(z)

            pbar.set_postfix({            gen_imgs = gen_imgs.cpu()

                'D': f'{d_loss.item():.4f}',        

                'G': f'{g_loss.item():.4f}'        self.generator.train()

            })        

                fig, axes = plt.subplots(4, 4, figsize=(8, 8))

        epoch_time = time.time() - epoch_start        for i, ax in enumerate(axes.flat):

        avg_g_loss = sum(g_losses) / len(g_losses)            img = gen_imgs[i, 0].numpy()

        avg_d_loss = sum(d_losses) / len(d_losses)            img = (img + 1) / 2

                    ax.imshow(img, cmap='gray', interpolation='nearest')

        print(f"\nEpoch {epoch+1}/{args.epochs} - {epoch_time:.1f}s")            ax.axis('off')

        print(f"  D: {avg_d_loss:.4f} | G: {avg_g_loss:.4f}")        

                plt.suptitle(f'Generated Sprites - Epoch {epoch}')

        # Save samples        plt.tight_layout()

        if (epoch + 1) % args.sample_interval == 0:        plt.savefig(f'{output_dir}/samples/epoch_{epoch:04d}.png', dpi=150)

            print(f"  Saving samples...")        plt.close()

            save_samples(generator, epoch + 1, args.sample_dir, args.noise_dim, device)    

            def save_model(self, epoch, output_dir):

        # Save checkpoints        """Save checkpoints"""

        if (epoch + 1) % args.checkpoint_interval == 0:        checkpoint = {

            checkpoint_path = os.path.join(args.output_dir, f'checkpoint_epoch_{epoch+1}.pth')            'epoch': epoch,

            torch.save({            'generator_state_dict': self.generator.state_dict(),

                'epoch': epoch + 1,            'discriminator_state_dict': self.discriminator.state_dict(),

                'generator_state_dict': generator.state_dict(),            'optimizer_G_state_dict': self.optimizer_G.state_dict(),

                'discriminator_state_dict': discriminator.state_dict(),            'optimizer_D_state_dict': self.optimizer_D.state_dict(),

                'optimizer_G_state_dict': optimizer_G.state_dict(),            'history': self.history,

                'optimizer_D_state_dict': optimizer_D.state_dict(),        }

                'g_loss': avg_g_loss,        

                'd_loss': avg_d_loss,        filename = f'{output_dir}/gan_checkpoint_epoch_{epoch}.pth'

            }, checkpoint_path)        torch.save(checkpoint, filename)

            print(f"  Checkpoint: {checkpoint_path}")        print(f"  Saved checkpoint: {filename}")

        

    # Save final    def plot_training_history(self, output_dir):

    final_g = os.path.join(args.output_dir, 'generator_final.pth')        """Plot metrics"""

    final_d = os.path.join(args.output_dir, 'discriminator_final.pth')        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

            

    torch.save(generator.state_dict(), final_g)        axes[0].plot(self.history['g_loss'], label='Generator Loss')

    torch.save(discriminator.state_dict(), final_d)        axes[0].plot(self.history['d_loss'], label='Discriminator Loss')

            axes[0].set_xlabel('Epoch')

    total_time = time.time() - start_time        axes[0].set_ylabel('Loss')

            axes[0].set_title('Training Losses')

    print("\n" + "=" * 80)        axes[0].legend()

    print("TRAINING COMPLETE!")        axes[0].grid(True)

    print("=" * 80)        

    print(f"Time: {total_time/60:.1f} minutes")        axes[1].plot(self.history['d_real_acc'], label='D Real Accuracy')

    print(f"Generator: {final_g}")        axes[1].plot(self.history['d_fake_acc'], label='D Fake Accuracy')

    print(f"Discriminator: {final_d}")        axes[1].set_xlabel('Epoch')

    print("=" * 80)        axes[1].set_ylabel('Accuracy')

        axes[1].set_title('Discriminator Accuracies')

def save_samples(generator, epoch, output_dir, noise_dim, device):        axes[1].legend()

    from torchvision.utils import save_image        axes[1].grid(True)

            

    generator.eval()        plt.tight_layout()

    with torch.no_grad():        plt.savefig(f'{output_dir}/training_history.png', dpi=150)

        samples_per_vowel = 5        plt.close()

        all_samples = []        print(f"Saved training history plot")

        

        for vowel_idx in range(5):

            z = torch.randn(samples_per_vowel, noise_dim).to(device)def main():

            labels = torch.full((samples_per_vowel,), vowel_idx).to(device)    parser = argparse.ArgumentParser()

            samples = generator(z, labels)    parser.add_argument('--epochs', type=int, default=300, help='Training epochs (default: 300)')

            all_samples.append(samples)    parser.add_argument('--batch_size', type=int, default=32)

            parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate (lower for stability)')

        all_samples = torch.cat(all_samples, dim=0)    parser.add_argument('--output_dir', type=str, default='../weights_sprites_v2')

            args = parser.parse_args()

        output_path = os.path.join(output_dir, f'samples_epoch_{epoch:04d}.png')    

        save_image(all_samples, output_path, nrow=5, normalize=True)    print("=" * 60)

        print("IMPROVED GAN TRAINING FOR HIGH-QUALITY SPRITES")

    generator.train()    print("Model: 4-layer FC (FPGA-friendly)")

    print("=" * 60)

if __name__ == "__main__":    

    parser = argparse.ArgumentParser()    # Load dataset

        print("\n1. Loading sprite dataset...")

    parser.add_argument('--data_dir', type=str, default='../dataset/hiragana_vowels_28x28')    dataset = SpriteDataset(

    parser.add_argument('--output_dir', type=str, default='weights_hiragana_improved')        color_mode='L',

    parser.add_argument('--sample_dir', type=str, default='samples_hiragana_improved')        auto_download=True,

            min_samples=100

    parser.add_argument('--epochs', type=int, default=300)    )

    parser.add_argument('--batch_size', type=int, default=64)    print(f"   ✓ Loaded {len(dataset)} sprites")

    parser.add_argument('--lr', type=float, default=0.0001)    

    parser.add_argument('--noise_dim', type=int, default=100)    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

        

    parser.add_argument('--sample_interval', type=int, default=10)    # Initialize trainer

    parser.add_argument('--checkpoint_interval', type=int, default=20)    print("\n2. Initializing improved GAN trainer...")

        trainer = ImprovedTrainer(

    parser.add_argument('--gpu', action='store_true')        latent_dim=64,

            lr=args.lr,

    args = parser.parse_args()        device='cuda'

        )

    print("\nConfiguration:")    

    for arg in vars(args):    # Train

        print(f"  {arg}: {getattr(args, arg)}")    print("\n3. Starting training...")

    print()    print(f"   Epochs: {args.epochs}")

        print(f"   Learning rate: {args.lr}")

    train_cgan(args)    print(f"   Batch size: {args.batch_size}")

    
    trainer.train(
        dataloader=dataloader,
        epochs=args.epochs,
        save_interval=20,
        output_dir=args.output_dir
    )
    
    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print(f"Output: {args.output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
