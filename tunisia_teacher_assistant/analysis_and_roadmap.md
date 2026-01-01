# Enhancement Analysis & Roadmap

## Current Status (MVP)
The current implementation is a functional skeleton with mocked or basic logic:
- **Nano Banana Text Encoder**: Uses simple string concatenation. Lacks true generative capabilities or deep context.
- **Dynamic Storyboard**: Simple keyword matching. Prompts are generic.
- **SDXL**: Code is present but commented out/mocked.
- **Frame Interpolation**: Placeholder logic.
- **Audio**: Basic `gTTS`. No background music mixing logic implemented yet.
- **Video**: Basic concatenation.

## Enhancement Roadmap

We will enhance the system step-by-step as requested:

### Step 1: Intelligent Script & Storyboarding (The "Brain")
- **Refine `Nano Banana`**: Implement a proper template engine (using `jinja2` logic) or integrate a lightweight local LLM (e.g., via `transformers` pipeline) to generate dynamic, culturally rich scripts.
- **Upgrade Storyboard**: Improve scene splitting logic and prompt engineering. Use "Subject" + "Topic" + "Style" to generate detailed SDXL prompts.

### Step 2: Real Visual Generation (The "Eye")
- **Activate SDXL**: Uncomment and optimize `SDXLImageGenerator` for the RTX 4060.
- **Optimization**: Ensure `torch.compile` or `enable_model_cpu_offload` is used for 8GB VRAM management.

### Step 3: Audio Depth (The "Voice")
- **Better TTS**: Switch to `TTS` (Coqui) or improved `gTTS` with post-processing (pitch/speed).
- **Audio Mixing**: Implement actual mixing of background music with voiceover using `moviepy` or `pydub`.

### Step 4: Cinematic Flow (The "Director")
- **Frame Interpolation**: Implement simple blending or optical flow if libraries permit.
- **Video Assembly**: Add transitions (fade-in/out), title cards, and subtitles.

### Step 5: UI & Experience
- Add progress bars, interactive configurations, and cached generation.
