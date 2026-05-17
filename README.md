# PromptToVideo AI

**Transform your text prompts into stunning videos using free and open-source AI models.**

PromptToVideo AI is a local web application that generates videos from text descriptions using state-of-the-art open-source diffusion models. Built with Gradio for a modern, intuitive interface inspired by tools like Kling AI, Runway, and Pika Labs.

---

## Features

- **Text-to-Video Generation**: Type a description and watch it come to life as a video
- **Multiple AI Models**: Choose from Zeroscope v2, ModelScope, and AnimateDiff
- **Customizable Settings**: Control aspect ratio, quality, duration, inference steps, guidance scale, and seed
- **Prompt Enhancement**: One-click prompt improvement with style-aware enhancement
- **Auto Negative Prompts**: Automatically generate negative prompts based on your content
- **Session Gallery**: Browse previously generated videos in the current session
- **Video Post-Processing**: Automatic ffmpeg encoding with H.264, sharpening, and aspect ratio adjustment
- **GPU & CPU Support**: Runs on CUDA GPU for speed, falls back to CPU with a warning
- **Dark Modern UI**: Sleek interface with neon purple/cyan accents

---

## Prerequisites

- **Python 3.10+** (Python 3.11 recommended)
- **CUDA GPU** (optional but strongly recommended for reasonable generation speed)
- **ffmpeg** (required for video post-processing)
- **8GB+ RAM** (16GB+ recommended)
- **10GB+ free disk space** for model downloads

### Installing ffmpeg

**Ubuntu/Debian:**
```bash
sudo apt update && sudo apt install ffmpeg
```

**macOS (Homebrew):**
```bash
brew install ffmpeg
```

**Windows:**
Download from [ffmpeg.org](https://ffmpeg.org/download.html) and add to PATH.

---

## Installation

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/prompt-to-video.git
cd prompt-to-video
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Linux/macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

**With CUDA GPU:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**CPU only:**
```bash
pip install -r requirements.txt
```

### 4. Configure environment (optional)
```bash
cp .env.example .env
# Edit .env with your settings (optional HF_TOKEN for gated models)
```

### 5. Run the application
```bash
python app.py
```

The app will launch at **http://localhost:7860**

---

## How to Use

1. **Enter a prompt** in the large text area describing the video you want
2. **Optionally click "Enhance Prompt"** to automatically improve your prompt
3. **Adjust settings** in the left sidebar:
   - Select an AI model
   - Choose video quality and aspect ratio
   - Set duration, inference steps, guidance scale
   - Optionally set a seed for reproducibility
4. **Click "Generate Video"** and wait for the generation to complete
5. **Watch the video** in the player, or download it using the download button
6. **Browse previous generations** in the Session Gallery

### Tips for Best Results

- **Be descriptive**: More detailed prompts produce better videos
- **Include motion cues**: Add words like "moving", "flying", "flowing", "dancing"
- **Use cinematic terms**: "cinematic lighting", "slow motion", "tracking shot"
- **Start with Zeroscope v2 XL**: Best quality/speed balance
- **Use 25+ inference steps**: For higher quality results
- **Set guidance scale 7-9**: For good prompt adherence without artifacts

---

## Models

| Model | HuggingFace ID | Resolution | Speed | Quality |
|-------|---------------|------------|-------|---------|
| Zeroscope v2 (576w) | `cerspense/zeroscope_v2_576w` | 576x320 | ⚡ Fast | Good |
| Zeroscope v2 XL | `cerspense/zeroscope_v2_XL` | 576x320 | 🔄 Medium | Great |
| ModelScope 1.7B | `damo-vilab/text-to-video-ms-1.7b` | 256x256 | 🔄 Medium | Good |
| AnimateDiff | `guoyww/animatediff-motion-adapter-v1-5-2` | 512x512 | 🐢 Slow | Creative |

All models are **100% free** and available on HuggingFace without API keys.

---

## Project Structure

```
prompt-to-video/
├── app.py                  # Main application entry point
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Git ignore rules
├── README.md               # This file
├── config.py               # Configuration constants
├── models/
│   ├── __init__.py
│   ├── loader.py           # Model loading with caching
│   └── generators.py       # Video generation logic
├── utils/
│   ├── __init__.py
│   ├── video_utils.py      # ffmpeg post-processing
│   └── prompt_utils.py     # Prompt enhancement helpers
├── ui/
│   ├── __init__.py
│   └── components.py       # Gradio UI components
└── outputs/                # Generated videos (gitignored)
```

---

## Troubleshooting

### Out of Memory (CUDA)
- Reduce video quality to "Low (256px)"
- Reduce duration to 2-3 seconds
- Reduce inference steps to 15-20
- Close other GPU applications

### Slow Generation on CPU
- CPU generation can take 10-30+ minutes per video
- A CUDA GPU is strongly recommended
- Use the smallest model (Zeroscope v2 576w) with low quality

### ffmpeg Not Found
- Install ffmpeg and ensure it's in your system PATH
- The app will still work without ffmpeg, but video quality may be reduced

### Model Download Fails
- Check your internet connection
- Models are 2-5GB each and download from HuggingFace
- Set `HF_TOKEN` in `.env` if the model requires authentication

---

## License

This project is licensed under the **MIT License**. See the [LICENSE](LICENSE) file for details.

The AI models used are released under their respective licenses by their creators:
- Zeroscope v2: Cerspense (Apache 2.0)
- ModelScope: DAMO Academy Alibaba (Apache 2.0)
- AnimateDiff: guoyww (Apache 2.0)

---

**Built with ❤️ using Python, Gradio, Diffusers, and HuggingFace**
