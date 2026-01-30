# L4: Diffusion Model From Scratch - Complete Implementation Guide

A comprehensive guide to building a diffusion model from scratch for image generation, understanding the mathematics and implementation details.

## 📋 Table of Contents
1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Project Structure](#project-structure)
4. [Step-by-Step Implementation](#step-by-step-implementation)
5. [Testing Your Application](#testing-your-application)
6. [Troubleshooting](#troubleshooting)
7. [Next Steps & Enhancements](#next-steps--enhancements)

---

## Overview

### What We're Building
A diffusion model implemented from scratch that can generate images by learning to reverse a diffusion process, starting from noise and gradually denoising to create realistic images.

### Example Use Cases
- Generate images from noise
- Image inpainting
- Super-resolution
- Style transfer

### How It Works
1. Forward process: Gradually add noise to images
2. Train model to predict noise at each step
3. Reverse process: Start from noise, gradually denoise
4. Generate new images through denoising

### Key Features
- **From Scratch** - No pre-built diffusion libraries
- **Educational** - Understand every component
- **Customizable** - Full control over architecture
- **Training** - Train on your own dataset

---

## Prerequisites

### Required Knowledge
- Advanced Python programming
- Deep understanding of neural networks
- Knowledge of PyTorch
- Understanding of probability and statistics
- Familiarity with image processing

### Required Software
- Python 3.8 or higher
- CUDA-capable GPU (highly recommended)
- pip (Python package installer)

### Required Accounts
- None (fully local implementation)

---

## Project Structure

```
diffusion-model/
│
├── data/                 # Training data
│   └── (images)
│
├── models/               # Saved models
│   └── (checkpoints)
│
├── generated/            # Generated images
│   └── (output images)
│
├── requirements.txt      # Dependencies
│
├── config.py            # Configuration
│
├── diffusion.py         # Diffusion process
│
├── unet.py              # U-Net architecture
│
├── trainer.py           # Training logic
│
├── sampler.py           # Sampling/generation
│
├── train.py             # Training script
│
├── generate.py          # Generation script
│
└── README.md            # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir diffusion-model
cd diffusion-model
python3 -m venv venv
source venv/bin/activate
mkdir data models generated
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
torch==2.1.0
torchvision==0.16.0
numpy==1.24.0
pillow==10.1.0
matplotlib==3.7.0
tqdm==4.66.0
```

Install: `pip install -r requirements.txt`

### Step 3: Create Configuration

Create `config.py`:
```python
class Config:
    # Data
    image_size = 64
    batch_size = 16
    num_workers = 4
    
    # Model
    channels = 3  # RGB
    base_channels = 64
    time_embed_dim = 128
    
    # Diffusion
    timesteps = 1000
    beta_start = 0.0001
    beta_end = 0.02
    beta_schedule = "linear"
    
    # Training
    epochs = 100
    learning_rate = 1e-4
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Sampling
    num_samples = 16
    sampling_timesteps = 250
    
    # Paths
    data_dir = "data"
    model_dir = "models"
    output_dir = "generated"
```

### Step 4: Create Diffusion Process

Create `diffusion.py`:
```python
import torch
import torch.nn as nn
import numpy as np

class DiffusionProcess:
    """Diffusion process for forward and reverse."""
    
    def __init__(self, timesteps=1000, beta_start=0.0001, beta_end=0.02):
        self.timesteps = timesteps
        
        # Create beta schedule
        self.betas = torch.linspace(beta_start, beta_end, timesteps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        
        # Precompute values for sampling
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
    
    def q_sample(self, x_start, t, noise=None):
        """Forward diffusion: add noise to image."""
        if noise is None:
            noise = torch.randn_like(x_start)
        
        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def p_sample(self, model, x, t):
        """Reverse diffusion: denoise one step."""
        # Predict noise
        predicted_noise = model(x, t)
        
        # Get alpha and beta for this timestep
        alpha_t = self.alphas[t].reshape(-1, 1, 1, 1)
        beta_t = self.betas[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        # Predict x_0
        pred_x_start = (x - sqrt_one_minus_alphas_cumprod_t * predicted_noise) / self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1)
        
        # Sample from posterior
        posterior_variance = beta_t * (1.0 - self.alphas_cumprod_prev[t].reshape(-1, 1, 1, 1)) / (1.0 - self.alphas_cumprod[t].reshape(-1, 1, 1, 1))
        
        if t[0] == 0:
            return pred_x_start
        else:
            noise = torch.randn_like(x)
            return pred_x_start + torch.sqrt(posterior_variance) * noise
```

### Step 5: Create U-Net Model

Create `unet.py`:
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TimeEmbedding(nn.Module):
    """Time step embedding."""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = time[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb

class Block(nn.Module):
    """Basic convolutional block."""
    
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        if up:
            self.conv1 = nn.Conv2d(2*in_ch, out_ch, 3, padding=1)
            self.transform = nn.ConvTranspose2d(out_ch, out_ch, 4, 2, 1)
        else:
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv2d(out_ch, out_ch, 4, 2, 1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.BatchNorm2d(out_ch)
        self.bnorm2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()
    
    def forward(self, x, t):
        # First conv
        h = self.bnorm1(self.relu(self.conv1(x)))
        # Time embedding
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(..., ) + (None, ) * 2]
        h = h + time_emb
        # Second conv
        h = self.bnorm2(self.relu(self.conv2(h)))
        # Down or Upsample
        return self.transform(h)

class UNet(nn.Module):
    """U-Net architecture for diffusion model."""
    
    def __init__(self, image_size=64, channels=3, base_channels=64, time_emb_dim=128):
        super().__init__()
        self.time_emb_dim = time_emb_dim
        self.time_embedding = TimeEmbedding(time_emb_dim)
        
        # Encoder
        self.down1 = Block(channels, base_channels, time_emb_dim)
        self.down2 = Block(base_channels, base_channels*2, time_emb_dim)
        self.down3 = Block(base_channels*2, base_channels*4, time_emb_dim)
        
        # Bottleneck
        self.bot1 = nn.Conv2d(base_channels*4, base_channels*8, 3, padding=1)
        self.bot2 = nn.Conv2d(base_channels*8, base_channels*4, 3, padding=1)
        
        # Decoder
        self.up1 = Block(base_channels*4, base_channels*2, time_emb_dim, up=True)
        self.up2 = Block(base_channels*2, base_channels, time_emb_dim, up=True)
        self.up3 = Block(base_channels, base_channels, time_emb_dim, up=True)
        self.out = nn.Conv2d(base_channels, channels, 1)
    
    def forward(self, x, timestep):
        # Time embedding
        t = self.time_embedding(timestep)
        
        # U-Net
        down1 = self.down1(x, t)
        down2 = self.down2(down1, t)
        down3 = self.down3(down2, t)
        
        bot1 = F.relu(self.bot1(down3))
        bot2 = F.relu(self.bot2(bot1))
        
        up1 = self.up1(bot2, t)
        up2 = self.up2(up1, t)
        up3 = self.up3(up2, t)
        out = self.out(up3)
        
        return out
```

### Step 6: Create Trainer

Create `trainer.py`:
```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from diffusion import DiffusionProcess
from unet import UNet

class Trainer:
    """Trainer for diffusion model."""
    
    def __init__(self, model, diffusion, dataloader, device, lr=1e-4):
        self.model = model.to(device)
        self.diffusion = diffusion
        self.dataloader = dataloader
        self.device = device
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        
        for batch in tqdm(self.dataloader):
            images = batch.to(self.device)
            
            # Sample random timesteps
            t = torch.randint(0, self.diffusion.timesteps, (images.shape[0],), device=self.device)
            
            # Sample noise
            noise = torch.randn_like(images)
            
            # Add noise to images
            noisy_images = self.diffusion.q_sample(images, t, noise)
            
            # Predict noise
            predicted_noise = self.model(noisy_images, t)
            
            # Calculate loss
            loss = self.criterion(predicted_noise, noise)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(self.dataloader)
```

### Step 7: Create Sampler

Create `sampler.py`:
```python
import torch
from diffusion import DiffusionProcess
from tqdm import tqdm

class Sampler:
    """Sample images from trained diffusion model."""
    
    def __init__(self, model, diffusion, device):
        self.model = model.to(device)
        self.diffusion = diffusion
        self.device = device
        self.model.eval()
    
    @torch.no_grad()
    def sample(self, shape, num_samples=16):
        """Generate samples."""
        # Start from noise
        x = torch.randn(shape, device=self.device)
        
        # Reverse diffusion
        for i in tqdm(reversed(range(self.diffusion.timesteps))):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            x = self.diffusion.p_sample(self.model, x, t)
        
        return x
```

### Step 8: Create Training Script

Create `train.py`:
```python
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from unet import UNet
from diffusion import DiffusionProcess
from trainer import Trainer
from config import Config

def main():
    # Load data
    transform = transforms.Compose([
        transforms.Resize((Config.image_size, Config.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5])
    ])
    
    dataset = datasets.ImageFolder(Config.data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=Config.batch_size, shuffle=True, num_workers=Config.num_workers)
    
    # Initialize model and diffusion
    model = UNet(
        image_size=Config.image_size,
        channels=Config.channels,
        base_channels=Config.base_channels,
        time_emb_dim=Config.time_embed_dim
    )
    
    diffusion = DiffusionProcess(
        timesteps=Config.timesteps,
        beta_start=Config.beta_start,
        beta_end=Config.beta_end
    )
    
    # Train
    trainer = Trainer(model, diffusion, dataloader, Config.device, Config.learning_rate)
    
    for epoch in range(Config.epochs):
        loss = trainer.train_epoch()
        print(f"Epoch {epoch+1}/{Config.epochs}, Loss: {loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"{Config.model_dir}/checkpoint_{epoch+1}.pth")

if __name__ == "__main__":
    main()
```

### Step 9: Create Generation Script

Create `generate.py`:
```python
import torch
from unet import UNet
from diffusion import DiffusionProcess
from sampler import Sampler
from config import Config
import torchvision.utils as vutils

def main():
    # Load model
    model = UNet(
        image_size=Config.image_size,
        channels=Config.channels,
        base_channels=Config.base_channels,
        time_emb_dim=Config.time_embed_dim
    )
    
    model.load_state_dict(torch.load(f"{Config.model_dir}/checkpoint_100.pth"))
    
    diffusion = DiffusionProcess(
        timesteps=Config.timesteps,
        beta_start=Config.beta_start,
        beta_end=Config.beta_end
    )
    
    # Generate samples
    sampler = Sampler(model, diffusion, Config.device)
    samples = sampler.sample((Config.num_samples, Config.channels, Config.image_size, Config.image_size))
    
    # Save images
    vutils.save_image(samples, f"{Config.output_dir}/generated.png", nrow=4, normalize=True)

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Training
1. Add images to `data/` folder
2. Run: `python train.py`
3. Monitor training loss
4. Verify checkpoints are saved

### Test 2: Generation
1. After training, run: `python generate.py`
2. Check generated images in `generated/` folder
3. Evaluate image quality

---

## Troubleshooting

### Problem: Out of memory
**Solution:** Reduce batch size, image size, or use gradient checkpointing.

### Problem: Training too slow
**Solution:** Use GPU, reduce timesteps, or use smaller model.

### Problem: Poor image quality
**Solution:** Train longer, use more data, adjust hyperparameters.

---

## Next Steps & Enhancements

1. **Conditional Generation** - Text-to-image
2. **Improved Architecture** - Attention mechanisms
3. **Better Sampling** - DDIM, DPM-Solver
4. **Larger Models** - Scale up architecture
5. **Fine-tuning** - Transfer learning

---

## Summary

You've built a diffusion model from scratch that:
✅ **Forward Process** - Adds noise to images  
✅ **Reverse Process** - Denoises to generate images  
✅ **U-Net Architecture** - Learns noise prediction  
✅ **Training** - Trains on your own data  
✅ **Generation** - Creates new images  

**Congratulations!** 🎉 You now understand diffusion models deeply.

---

## Additional Resources

- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [U-Net Architecture](https://arxiv.org/abs/1505.04597)

Happy training! 🚀
