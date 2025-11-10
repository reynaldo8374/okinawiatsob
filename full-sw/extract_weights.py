"""
Weight Extraction and Export for FPGA Implementation
Ekstrak weight dan bias dari trained model untuk digunakan di FPGA
"""

import torch
import numpy as np
import json
import os
from gan_model import Generator


class WeightExtractor:
    """Extract and format weights for FPGA implementation"""
    
    def __init__(self, checkpoint_path):
        self.checkpoint_path = checkpoint_path
        self.generator = None
        self.weights = {}
        
        self.load_model()
        
    def load_model(self):
        """Load trained generator model"""
        print(f"Loading model from {self.checkpoint_path}")
        checkpoint = torch.load(self.checkpoint_path, map_location='cpu', weights_only=False)
        
        self.generator = Generator(latent_dim=64)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.generator.eval()
        
        print("Model loaded successfully!")
        
    def extract_all_weights(self):
        """Extract all weights and biases from generator"""
        print("\nExtracting weights and biases...")
        
        layer_idx = 0
        for name, param in self.generator.named_parameters():
            if 'weight' in name or 'bias' in name:
                weight_np = param.detach().cpu().numpy()
                
                # Store with layer information
                self.weights[name] = {
                    'data': weight_np,
                    'shape': weight_np.shape,
                    'layer_idx': layer_idx,
                    'type': 'weight' if 'weight' in name else 'bias'
                }
                
                print(f"  {name}: shape={weight_np.shape}, "
                      f"range=[{weight_np.min():.4f}, {weight_np.max():.4f}]")
                
                if 'weight' in name:
                    layer_idx += 1
        
        return self.weights
    
    def quantize_weights(self, bits=16):
        """
        Quantize weights to fixed-point representation for FPGA
        
        Args:
            bits: Number of bits for fixed-point (default 16-bit)
        
        Returns:
            quantized_weights: Dictionary with quantized weights
        """
        print(f"\nQuantizing weights to {bits}-bit fixed-point...")
        
        quantized = {}
        
        for name, weight_info in self.weights.items():
            data = weight_info['data']
            
            # Find global min/max for scaling
            w_min = data.min()
            w_max = data.max()
            w_range = max(abs(w_min), abs(w_max))
            
            # Scale to use full range of fixed-point representation
            # For signed representation: -2^(bits-1) to 2^(bits-1)-1
            max_int = 2 ** (bits - 1) - 1
            scale_factor = max_int / w_range if w_range > 0 else 1.0
            
            # Quantize
            quantized_data = np.round(data * scale_factor).astype(np.int32)
            
            quantized[name] = {
                'data': quantized_data,
                'shape': data.shape,
                'scale_factor': float(scale_factor),
                'original_range': [float(w_min), float(w_max)],
                'bits': bits,
                'type': weight_info['type']
            }
            
            print(f"  {name}: scale={scale_factor:.4f}, "
                  f"quant_range=[{quantized_data.min()}, {quantized_data.max()}]")
        
        return quantized
    
    def save_weights_for_fpga(self, output_dir, format='text'):
        """
        Save weights in format suitable for FPGA implementation
        
        Args:
            output_dir: Directory to save weights
            format: 'text', 'numpy', or 'json'
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save original floating-point weights
        print(f"\nSaving original weights to {output_dir}...")
        self._save_float_weights(output_dir)
        
        # Save quantized weights (16-bit)
        print(f"\nSaving 16-bit quantized weights to {output_dir}...")
        quantized_16bit = self.quantize_weights(bits=16)
        self._save_quantized_weights(output_dir, quantized_16bit, '16bit')
        
        # Save quantized weights (8-bit for smaller FPGA)
        print(f"\nSaving 8-bit quantized weights to {output_dir}...")
        quantized_8bit = self.quantize_weights(bits=8)
        self._save_quantized_weights(output_dir, quantized_8bit, '8bit')
        
        # Save architecture info
        self._save_architecture_info(output_dir)
        
        print(f"\n✓ All weights saved to {output_dir}")
    
    def _save_float_weights(self, output_dir):
        """Save floating-point weights"""
        float_dir = os.path.join(output_dir, 'float32')
        os.makedirs(float_dir, exist_ok=True)
        
        for name, weight_info in self.weights.items():
            # Save as numpy array
            safe_name = name.replace('.', '_')
            np.save(f"{float_dir}/{safe_name}.npy", weight_info['data'])
            
            # Also save as text for easy inspection
            np.savetxt(f"{float_dir}/{safe_name}.txt", 
                      weight_info['data'].reshape(-1), 
                      fmt='%.6f')
    
    def _save_quantized_weights(self, output_dir, quantized_weights, suffix):
        """Save quantized weights"""
        quant_dir = os.path.join(output_dir, suffix)
        os.makedirs(quant_dir, exist_ok=True)
        
        for name, weight_info in quantized_weights.items():
            safe_name = name.replace('.', '_')
            
            # Save as numpy array
            np.save(f"{quant_dir}/{safe_name}.npy", weight_info['data'])
            
            # Save as text (hex format for FPGA)
            with open(f"{quant_dir}/{safe_name}_hex.txt", 'w') as f:
                data_flat = weight_info['data'].reshape(-1)
                for val in data_flat:
                    # Convert to hex (handle negative numbers with two's complement)
                    if val < 0:
                        val = (1 << weight_info['bits']) + val
                    f.write(f"{val:04X}\n")
            
            # Save metadata
            metadata = {
                'shape': [int(x) for x in weight_info['shape']],
                'scale_factor': weight_info['scale_factor'],
                'original_range': weight_info['original_range'],
                'bits': weight_info['bits'],
                'type': weight_info['type']
            }
            
            with open(f"{quant_dir}/{safe_name}_meta.json", 'w') as f:
                json.dump(metadata, f, indent=2)
    
    def _save_architecture_info(self, output_dir):
        """Save network architecture information for FPGA implementation"""
        arch_info = {
            'network_type': 'GAN Generator',
            'input_size': 64,  # latent dimension
            'output_size': 256,  # 16x16 image
            'layers': []
        }
        
        # Extract layer information
        for name, weight_info in self.weights.items():
            if 'weight' in name:
                layer_info = {
                    'name': name,
                    'type': 'Linear',
                    'input_dim': int(weight_info['shape'][1]),
                    'output_dim': int(weight_info['shape'][0]),
                    'activation': 'tanh',  # All layers use tanh
                    'has_bias': True
                }
                arch_info['layers'].append(layer_info)
        
        with open(f"{output_dir}/architecture.json", 'w') as f:
            json.dump(arch_info, f, indent=2)
        
        print(f"  Saved architecture info to {output_dir}/architecture.json")


def test_quantized_inference(extractor, quantized_weights):
    """
    Test inference with quantized weights to verify accuracy
    """
    print("\nTesting quantized inference...")
    
    # Generate test input
    z = torch.randn(1, 64)
    
    # Original inference
    with torch.no_grad():
        original_output = extractor.generator(z)
    
    # Simulated quantized inference (dequantize weights)
    generator_quant = Generator(latent_dim=64)
    
    # Load quantized weights back (dequantized)
    state_dict = {}
    for name, weight_info in quantized_weights.items():
        scale = weight_info['scale_factor']
        quant_data = weight_info['data']
        dequant_data = quant_data / scale
        state_dict[name] = torch.FloatTensor(dequant_data)
    
    generator_quant.load_state_dict(state_dict)
    generator_quant.eval()
    
    with torch.no_grad():
        quant_output = generator_quant(z)
    
    # Compare outputs
    diff = torch.abs(original_output - quant_output)
    print(f"  Max difference: {diff.max().item():.6f}")
    print(f"  Mean difference: {diff.mean().item():.6f}")
    print(f"  RMSE: {torch.sqrt(torch.mean(diff**2)).item():.6f}")


def main():
    import sys
    
    if len(sys.argv) > 1:
        checkpoint_path = sys.argv[1]
    else:
        # Default to final checkpoint
        checkpoint_path = '../weights/gan_checkpoint_epoch_final.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        print("Please train the model first or provide a valid checkpoint path.")
        return
    
    print("=" * 60)
    print("Weight Extraction for FPGA Implementation")
    print("=" * 60)
    
    # Extract weights
    extractor = WeightExtractor(checkpoint_path)
    extractor.extract_all_weights()
    
    # Save for FPGA
    output_dir = '../weights/fpga_weights'
    extractor.save_weights_for_fpga(output_dir)
    
    # Test quantization accuracy
    quantized_16bit = extractor.quantize_weights(bits=16)
    test_quantized_inference(extractor, quantized_16bit)
    
    print("\n" + "=" * 60)
    print(f"✓ Weight extraction complete!")
    print(f"  Weights saved to: {output_dir}")
    print(f"  Ready for FPGA implementation!")
    print("=" * 60)


if __name__ == "__main__":
    main()
