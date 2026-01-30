# L1: AI Image Generation - Complete Implementation Guide

A beginner-friendly guide to building an AI image generation application that creates images from text descriptions using diffusion models.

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
An AI image generation application that creates images from text prompts using state-of-the-art diffusion models like DALL-E, Stable Diffusion, or Midjourney API.

### Example Prompts
- "A futuristic cityscape at sunset with flying cars"
- "A cute robot reading a book in a library"
- "Abstract art with vibrant colors and geometric shapes"
- "A serene mountain landscape with a lake"

### How It Works
1. User provides a text description (prompt)
2. System sends prompt to image generation API
3. AI model generates image based on prompt
4. Generated image is displayed to user
5. User can download or modify the image

### Key Features
- **Text-to-Image** - Generate images from text descriptions
- **Style Control** - Control artistic style and parameters
- **Image Variations** - Generate variations of images
- **Batch Generation** - Create multiple images at once

---

## Prerequisites

### Required Knowledge
- Basic Python programming
- Understanding of API concepts
- Basic knowledge of image formats

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account (for DALL-E)
- Or Hugging Face account (for Stable Diffusion)
- Or Replicate account (for various models)

---

## Project Structure

```
image-generator/
│
├── generated_images/       # Store generated images
│   └── (images saved here)
│
├── .env                    # API keys
│
├── requirements.txt        # Dependencies
│
├── config.py              # Configuration
│
├── image_generator.py     # Image generation logic
│
├── main.py                # Main application
│
└── README.md              # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir image-generator
cd image-generator
python3 -m venv venv
source venv/bin/activate
mkdir generated_images
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
openai==1.10.0
pillow==10.1.0
streamlit==1.31.0
python-dotenv==1.0.0
requests==2.31.0
```

Install: `pip install -r requirements.txt`

### Step 3: Set Up API Keys

Create `.env`:
```
OPENAI_API_KEY=your_api_key_here
# Or for Stable Diffusion via Replicate:
# REPLICATE_API_TOKEN=your_token_here
```

### Step 4: Create Configuration

Create `config.py`:
```python
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
REPLICATE_API_TOKEN = os.getenv("REPLICATE_API_TOKEN", None)
GENERATED_IMAGES_DIR = "generated_images"

# Image generation settings
IMAGE_SIZE = "1024x1024"  # Options: "256x256", "512x512", "1024x1024"
IMAGE_QUALITY = "standard"  # Options: "standard", "hd"
NUMBER_OF_IMAGES = 1  # Number of images to generate per prompt
```

### Step 5: Create Image Generator

Create `image_generator.py`:
```python
import os
import requests
from openai import OpenAI
from config import (
    OPENAI_API_KEY, 
    IMAGE_SIZE, 
    IMAGE_QUALITY, 
    NUMBER_OF_IMAGES,
    GENERATED_IMAGES_DIR
)

def generate_image_dalle(prompt, size=IMAGE_SIZE, quality=IMAGE_QUALITY, n=NUMBER_OF_IMAGES):
    """
    Generate image using DALL-E API.
    
    Args:
        prompt: Text description of the image
        size: Image size (e.g., "1024x1024")
        quality: Image quality ("standard" or "hd")
        n: Number of images to generate
    
    Returns:
        List of image URLs
    """
    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        
        response = client.images.generate(
            model="dall-e-3",  # or "dall-e-2" for older version
            prompt=prompt,
            size=size,
            quality=quality,
            n=n
        )
        
        image_urls = [image.url for image in response.data]
        return image_urls
    
    except Exception as e:
        print(f"Error generating image: {e}")
        return []

def download_image(image_url, save_path):
    """Download image from URL and save locally."""
    try:
        response = requests.get(image_url)
        response.raise_for_status()
        
        with open(save_path, 'wb') as f:
            f.write(response.content)
        
        return True
    except Exception as e:
        print(f"Error downloading image: {e}")
        return False

def generate_and_save_image(prompt, filename=None):
    """
    Generate image and save it locally.
    
    Args:
        prompt: Text description
        filename: Optional filename (without extension)
    
    Returns:
        Path to saved image
    """
    # Generate image
    image_urls = generate_image_dalle(prompt)
    
    if not image_urls:
        return None
    
    # Create directory if it doesn't exist
    os.makedirs(GENERATED_IMAGES_DIR, exist_ok=True)
    
    # Save first image
    if filename is None:
        # Generate filename from prompt (first 30 chars)
        filename = "".join(c for c in prompt[:30] if c.isalnum() or c in (' ', '-', '_')).strip()
        filename = filename.replace(' ', '_')
    
    save_path = os.path.join(GENERATED_IMAGES_DIR, f"{filename}.png")
    
    # Download and save
    if download_image(image_urls[0], save_path):
        return save_path
    
    return None

def generate_image_stable_diffusion(prompt, negative_prompt=""):
    """
    Generate image using Stable Diffusion via Replicate.
    Requires REPLICATE_API_TOKEN in .env
    
    Args:
        prompt: Text description
        negative_prompt: What to avoid in the image
    
    Returns:
        Image URL
    """
    try:
        import replicate
        
        output = replicate.run(
            "stability-ai/stable-diffusion:db21e45d3f7023abc2a46ee38a23973f6dce16bb082a930b0c49861f96d1e5bf",
            input={
                "prompt": prompt,
                "negative_prompt": negative_prompt
            }
        )
        
        return output[0] if output else None
    
    except Exception as e:
        print(f"Error with Stable Diffusion: {e}")
        return None
```

### Step 6: Create Main Application

Create `main.py`:
```python
import os
from image_generator import generate_and_save_image, generate_image_dalle
from config import GENERATED_IMAGES_DIR

def display_generated_images():
    """Display list of previously generated images."""
    if not os.path.exists(GENERATED_IMAGES_DIR):
        return []
    
    images = [f for f in os.listdir(GENERATED_IMAGES_DIR) 
              if f.endswith(('.png', '.jpg', '.jpeg'))]
    return images

def main():
    """Main function."""
    print("=" * 60)
    print("🎨 AI Image Generator")
    print("=" * 60)
    
    # Check API key
    from config import OPENAI_API_KEY
    if not OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY not found in .env file!")
        return
    
    print("\n" + "=" * 60)
    print("Enter a description to generate an image")
    print("Type 'quit' to exit, 'list' to see previous images")
    print("=" * 60)
    
    while True:
        prompt = input("\n🎨 Your prompt: ").strip()
        
        if prompt.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if prompt.lower() == 'list':
            images = display_generated_images()
            if images:
                print(f"\nGenerated images ({len(images)}):")
                for img in images:
                    print(f"  - {img}")
            else:
                print("No images generated yet.")
            continue
        
        if not prompt:
            print("Please enter a prompt.")
            continue
        
        # Generate image
        print("\n🎨 Generating image...")
        print("This may take 10-30 seconds...")
        
        image_path = generate_and_save_image(prompt)
        
        if image_path:
            print(f"\n✓ Image generated successfully!")
            print(f"Saved to: {image_path}")
            
            # Optionally open image
            try:
                from PIL import Image
                img = Image.open(image_path)
                img.show()
            except:
                print("(Could not display image automatically)")
        else:
            print("\n✗ Failed to generate image. Please try again.")

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Generation
1. Run: `python main.py`
2. Enter a simple prompt: "A red apple on a white background"
3. Wait for image generation
4. Verify image is saved

### Test 2: Different Styles
Try various prompts:
- "Abstract art with blue and green colors"
- "A futuristic robot in a cyberpunk city"
- "A peaceful forest scene with sunlight"

---

## Troubleshooting

### Problem: "API key not found"
**Solution:** Ensure `.env` file exists with `OPENAI_API_KEY=your_key`

### Problem: "Rate limit exceeded"
**Solution:** You've hit API rate limits. Wait a few minutes or upgrade plan.

### Problem: Generated image doesn't match prompt
**Solution:** Be more specific in prompts. Include style, colors, composition details.

### Problem: Image generation is slow
**Solution:** This is normal. DALL-E 3 can take 10-30 seconds per image.

---

## Next Steps & Enhancements

### Basic Enhancements
1. **Web Interface** - Add Streamlit UI for better UX
2. **Image Variations** - Generate variations of existing images
3. **Prompt Templates** - Pre-defined prompt templates
4. **Image Editing** - Edit generated images with inpainting

### Advanced Enhancements
1. **Style Transfer** - Apply artistic styles to images
2. **Image-to-Image** - Modify existing images based on prompts
3. **Batch Generation** - Generate multiple images at once
4. **Prompt Engineering** - Advanced prompt optimization
5. **Local Models** - Use Stable Diffusion locally

### Web Interface Example (Streamlit)

Create `app.py`:
```python
import streamlit as st
from image_generator import generate_image_dalle, download_image
from config import GENERATED_IMAGES_DIR
import os
from PIL import Image

st.set_page_config(page_title="AI Image Generator", page_icon="🎨")

st.title("🎨 AI Image Generator")

# Prompt input
prompt = st.text_area(
    "Describe the image you want to generate:",
    placeholder="e.g., A futuristic cityscape at sunset with flying cars",
    height=100
)

# Options
col1, col2 = st.columns(2)
with col1:
    size = st.selectbox("Image Size", ["1024x1024", "512x512", "256x256"])
with col2:
    quality = st.selectbox("Quality", ["standard", "hd"])

if st.button("Generate Image", type="primary"):
    if prompt:
        with st.spinner("Generating image (this may take 10-30 seconds)..."):
            image_urls = generate_image_dalle(prompt, size=size, quality=quality)
            
            if image_urls:
                st.success("Image generated!")
                st.image(image_urls[0], caption=prompt, use_container_width=True)
                
                # Download button
                if st.button("Download Image"):
                    os.makedirs(GENERATED_IMAGES_DIR, exist_ok=True)
                    filename = f"generated_{len(os.listdir(GENERATED_IMAGES_DIR))}.png"
                    save_path = os.path.join(GENERATED_IMAGES_DIR, filename)
                    if download_image(image_urls[0], save_path):
                        st.success(f"Image saved to {save_path}")
            else:
                st.error("Failed to generate image. Please try again.")
    else:
        st.warning("Please enter a prompt.")

# Show previous images
if os.path.exists(GENERATED_IMAGES_DIR):
    images = [f for f in os.listdir(GENERATED_IMAGES_DIR) 
              if f.endswith(('.png', '.jpg', '.jpeg'))]
    if images:
        st.sidebar.title("Previous Images")
        for img_file in images[-5:]:  # Show last 5
            img_path = os.path.join(GENERATED_IMAGES_DIR, img_file)
            st.sidebar.image(img_path, caption=img_file, use_container_width=True)
```

Run: `streamlit run app.py`

---

## Summary

You've built an AI image generation app that:
✅ **Generates Images** - Creates images from text prompts  
✅ **Saves Images** - Stores generated images locally  
✅ **Customizable** - Control size, quality, and style  
✅ **Interactive** - Easy-to-use interface  

**Congratulations!** 🎉 You now have a working AI image generator.

---

## Additional Resources

- [OpenAI DALL-E API](https://platform.openai.com/docs/guides/images)
- [Stable Diffusion](https://stability.ai/)
- [Replicate](https://replicate.com/)
- [Prompt Engineering Guide](https://platform.openai.com/docs/guides/images/prompting)

Happy creating! 🚀
