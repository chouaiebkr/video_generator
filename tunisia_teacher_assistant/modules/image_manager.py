"""
Enhanced SDXL Image Generator with RTX 4060 optimizations,
Arabic prompt engineering, and educational content focus
"""

import os
import sys
import json
import logging
import hashlib
import time
import gc
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union, Any
from dataclasses import dataclass, field
from enum import Enum
from contextlib import contextmanager
import warnings

import torch
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
from tqdm import tqdm

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Enums for configuration
class ModelPrecision(Enum):
    FP16 = "fp16"
    BF16 = "bf16"
    FP32 = "fp32"

class SchedulerType(Enum):
    EULER = "euler"
    DPM = "dpm"
    DDIM = "ddim"
    PNDM = "pndm"
    LMS = "lms"

class ImageQuality(Enum):
    DRAFT = "draft"  # 15 steps, 512x512
    STANDARD = "standard"  # 25 steps, 768x768
    HIGH = "high"  # 35 steps, 1024x1024
    ULTRA = "ultra"  # 50 steps, 1024x1024 with refiner

# Data classes for configuration
@dataclass
class GPUConfig:
    """GPU optimization configuration for RTX 4060"""
    enable_cuda: bool = True
    use_tf32: bool = True  # TensorFloat32 for faster math
    enable_cudnn_benchmark: bool = True
    memory_efficient_attention: bool = True
    channels_last: bool = True  # Memory layout optimization
    compile_model: bool = True  # Torch 2.0 compile for speed
    enable_xformers: bool = True
    enable_vae_slicing: bool = True  # Memory saving
    enable_vae_tiling: bool = True  # Memory saving for large images
    sequential_cpu_offload: bool = True
    model_cpu_offload: bool = True
    max_memory_allocated: int = 7000  # MB (leave 1GB for system)

@dataclass
class GenerationConfig:
    """Image generation configuration"""
    # Switch to Juggernaut XL for superior photorealism foundation (Layer 3 base)
    model_id: str = "RunDiffusion/Juggernaut-XL-v9" 
    refiner_model_id: str = "stabilityai/stable-diffusion-xl-refiner-1.0"
    use_refiner: bool = True
    precision: ModelPrecision = ModelPrecision.FP16
    scheduler: SchedulerType = SchedulerType.DPM
    quality: ImageQuality = ImageQuality.STANDARD
    default_steps: Dict[ImageQuality, int] = field(default_factory=lambda: {
        ImageQuality.DRAFT: 20,
        ImageQuality.STANDARD: 30, # Juggernaut likes 30-40 steps
        ImageQuality.HIGH: 45,
        ImageQuality.ULTRA: 60
    })
    default_size: Dict[ImageQuality, Tuple[int, int]] = field(default_factory=lambda: {
        ImageQuality.DRAFT: (832, 1216), # Juggernaut optimal ratios
        ImageQuality.STANDARD: (832, 1216),
        ImageQuality.HIGH: (1024, 1024),
        ImageQuality.ULTRA: (1024, 1024)
    })
    guidance_scale: float = 6.0 # Lower guidance for Juggernaut (5-7 range)
    seed: Optional[int] = None
    batch_size: int = 1
    enable_safety_checker: bool = False

@dataclass
class EducationalPromptConfig:
    """Educational prompt enhancement configuration"""
    # Updated for Juggernaut Natural Language + Pixar Style Enforcement
    style_presets: Dict[str, str] = field(default_factory=lambda: {
        "educational": "3D render, Disney Pixar style, bright and friendly, smooth textures, educational context",
        "mathematical": "3D visualization of math concepts, clean geometry, Pixar animation style, clear and vibrant",
        "scientific": "3D scientific illustration, stylized lab environment, Pixar movie aesthetic, high detail",
        "historical": "3D animated history scene, Disney style character, period accurate but stylized, vibrant colors",
        "tunisian": "A 3D animated scene in Tunisia, Pixar style, warm Mediterranean lighting, cultural details"
    })
    negative_prompt: str = ("photorealistic, raw photo, realistic skin texture, noise, film grain, "
                          "ugly, distorted, blurry, watermark, text, signature, low quality")
    tunisian_elements: List[str] = field(default_factory=lambda: [
        "Tunisian architecture background",
        "traditional patterns",
        "Mediterranean atmosphere",
        "Tunisian flag colors accent",
        "bright sunny lighting"
    ])
    subject_specific: Dict[str, str] = field(default_factory=lambda: {
        "math": "equations floating in air, geometric shapes, numbers",
        "science": "lab equipment, molecules, natural forces",
        "history": "ancient ruins, historical figures",
        "geography": "3D map terrain, globe, nature",
        "arabic": "Arabic calligraphy art, floating letters",
        "french": "Eiffel tower icon, French flag colors"
    })

# ... [Configuration Classes Above] ...

class EnhancedSDXLImageGenerator:
    """
    Enhanced SDXL Image Generator optimized for RTX 4060 with
    educational content focus and Tunisian context (Layer 3: Quality Checker)
    """
    
    def __init__(self, 
                 gpu_config: Optional[GPUConfig] = None,
                 gen_config: Optional[GenerationConfig] = None,
                 prompt_config: Optional[EducationalPromptConfig] = None):
        
        self.gpu_config = gpu_config or GPUConfig()
        self.gen_config = gen_config or GenerationConfig()
        self.prompt_config = prompt_config or EducationalPromptConfig()
        
        self.device = None
        self.pipeline = None
        self.refiner = None
        self.is_loaded = False
        
        # Cache for generated images
        self.image_cache = {}
        
        # Initialize GPU optimizations
        self._setup_gpu_environment()
        
        logger.info(f"EnhancedSDXLImageGenerator initialized for {self.device}")

    def _setup_gpu_environment(self):
        """Setup GPU environment with RTX 4060 optimizations"""
        if self.gpu_config.enable_cuda and torch.cuda.is_available():
            self.device = torch.device("cuda")
            
            # RTX 4060 specific optimizations
            torch.backends.cuda.matmul.allow_tf32 = self.gpu_config.use_tf32
            torch.backends.cudnn.allow_tf32 = self.gpu_config.use_tf32
            torch.backends.cudnn.benchmark = self.gpu_config.enable_cudnn_benchmark
            
            # Memory efficient attention
            if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
                torch.backends.cuda.enable_mem_efficient_sdp(True)
                torch.backends.cuda.enable_flash_sdp(True)
            
            # Set memory limits for RTX 4060 (8GB)
            torch.cuda.set_per_process_memory_fraction(
                self.gpu_config.max_memory_allocated / 8192  # 8GB total
            )
            
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
            logger.info(f"CUDA: {torch.version.cuda}")
            logger.info(f"Memory allocated: {self.gpu_config.max_memory_allocated}MB")
            
        else:
            self.device = torch.device("cpu")
            self.gpu_config.enable_cuda = False
            logger.warning("GPU not available, using CPU (slow!)")

    @contextmanager
    def _memory_context(self):
        """Context manager for memory optimization"""
        try:
            yield
        finally:
            # Clear cache and collect garbage
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            gc.collect()

    def _set_scheduler(self):
        """Set the diffusion scheduler"""
        from diffusers import (EulerDiscreteScheduler, DPMSolverMultistepScheduler,
                              DDIMScheduler, PNDMScheduler, LMSDiscreteScheduler)
        
        scheduler_map = {
            SchedulerType.EULER: EulerDiscreteScheduler,
            SchedulerType.DPM: DPMSolverMultistepScheduler,
            SchedulerType.DDIM: DDIMScheduler,
            SchedulerType.PNDM: PNDMScheduler,
            SchedulerType.LMS: LMSDiscreteScheduler
        }
        
        scheduler_class = scheduler_map.get(
            self.gen_config.scheduler, 
            DPMSolverMultistepScheduler
        )
        
        self.pipeline.scheduler = scheduler_class.from_config(
            self.pipeline.scheduler.config
        )

    def _load_pipeline(self):
        """Load SDXL pipeline with optimizations"""
        if self.is_loaded:
            return
        
        logger.info(f"Loading SDXL model: {self.gen_config.model_id}")
        
        start_time = time.time()
        
        try:
            from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline
            
            # Determine torch dtype
            if self.gen_config.precision == ModelPrecision.FP16:
                torch_dtype = torch.float16
            elif self.gen_config.precision == ModelPrecision.BF16:
                torch_dtype = torch.bfloat16
            else:
                torch_dtype = torch.float32
            
            # Load base model
            self.pipeline = StableDiffusionXLPipeline.from_pretrained(
                self.gen_config.model_id,
                torch_dtype=torch_dtype,
                use_safetensors=True,
                variant="fp16" if torch_dtype == torch.float16 else None
            )
            
            # Move to device
            if self.device.type == "cuda":
                self.pipeline = self.pipeline.to(self.device)
                
                # Apply memory optimizations
                if self.gpu_config.enable_vae_slicing:
                    self.pipeline.enable_vae_slicing()
                if self.gpu_config.enable_vae_tiling:
                    self.pipeline.enable_vae_tiling()
                if self.gpu_config.sequential_cpu_offload:
                    self.pipeline.enable_sequential_cpu_offload()
                if self.gpu_config.model_cpu_offload:
                    self.pipeline.enable_model_cpu_offload()
                if self.gpu_config.enable_xformers:
                    try:
                        self.pipeline.enable_xformers_memory_efficient_attention()
                    except ImportError:
                        logger.warning("Xformers not available")
                
                # Compile model for speed (PyTorch 2.0+)
                if self.gpu_config.compile_model and hasattr(torch, 'compile'):
                    try:
                        self.pipeline.unet = torch.compile(
                            self.pipeline.unet, 
                            mode="reduce-overhead",
                            fullgraph=True
                        )
                        logger.info("Model compiled for faster inference")
                    except Exception as e:
                        logger.warning(f"Model compilation failed: {e}")
            
            # Set scheduler
            self._set_scheduler()
            
            # Disable safety checker for speed
            if not self.gen_config.enable_safety_checker:
                self.pipeline.safety_checker = None
            
            # Load refiner if requested
            if self.gen_config.use_refiner and self.gen_config.refiner_model_id:
                logger.info(f"Loading refiner: {self.gen_config.refiner_model_id}")
                self.refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                    self.gen_config.refiner_model_id,
                    torch_dtype=torch_dtype,
                    use_safetensors=True,
                    variant="fp16" if torch_dtype == torch.float16 else None
                )
                
                if self.device.type == "cuda":
                    self.refiner = self.refiner.to(self.device)
                    if self.gpu_config.enable_vae_slicing:
                        self.refiner.enable_vae_slicing()
                    if self.gpu_config.sequential_cpu_offload:
                        self.refiner.enable_sequential_cpu_offload()
            
            self.is_loaded = True
            load_time = time.time() - start_time
            logger.info(f"Model loaded in {load_time:.2f} seconds")
            
        except Exception as e:
            logger.error(f"Failed to load pipeline: {e}")
            raise

    def _enhance_prompt(self, 
                       base_prompt: str, 
                       subject: str = None,
                       style: str = "educational",
                       add_tunisian: bool = True) -> str:
        """
        Layer 3: Quality Checker (Prompt Engineering).
        Converts keywords into a Juggernaut-friendly natural sentence with Pixar styling.
        """
        # 1. Arabic Foundation Check
        # Convert Arabic concepts to English if needed (SDXL/Juggernaut requirement)
        if any('\u0600' <= c <= '\u06FF' for c in base_prompt):
            base_prompt = self._arabic_to_english_prompt(base_prompt)
            
        main_subject = base_prompt
        
        # 2. Tunisian Fine-Tuner Reinforcement
        tunisian_context = ""
        if add_tunisian:
            import random
            element = random.choice(self.prompt_config.tunisian_elements)
            tunisian_context = f"set in a {element}"
        
        # 3. Quality Checker (Style Enforcement)
        style_desc = self.prompt_config.style_presets.get(style, "3D render, Pixar style")
        topic_context = ""
        if subject and subject.lower() in self.prompt_config.subject_specific:
            topic_context = f"featuring {self.prompt_config.subject_specific[subject.lower()]}"

        # Combine into Juggernaut Natural Language
        enhanced = f"Cinematic 3D shot of {main_subject}, {topic_context}, {tunisian_context}, {style_desc}."
        enhanced += " Masterpiece, 8k resolution, trending on artstation, unreal engine 5 render, volumetrics, high contrast."
        
        return enhanced

    
    def _arabic_to_english_prompt(self, arabic_prompt: str) -> str:
        """
        Convert Arabic educational concepts to English for SDXL
        SDXL works better with English prompts
        """
        # Common Arabic educational terms to English
        translation_map = {
            # Math terms
            "رياضيات": "mathematics",
            "جبر": "algebra",
            "هندسة": "geometry",
            "حساب": "arithmetic",
            "كسور": "fractions",
            "نسبة": "ratio",
            "مئوية": "percentage",
            "معادلة": "equation",
            "مثلث": "triangle",
            "دائرة": "circle",
            "مربع": "square",
            
            # Science terms
            "علوم": "science",
            "فيزياء": "physics",
            "كيمياء": "chemistry",
            "أحياء": "biology",
            "تجربة": "experiment",
            "مختبر": "laboratory",
            "خريطة": "map",
            "مناخ": "climate",
            "بيئة": "environment",
            
            # Educational context
            "درس": "lesson",
            "تعليم": "education",
            "مدرسة": "school",
            "صف": "classroom",
            "تلميذ": "student",
            "معلم": "teacher",
            "كتاب": "textbook",
            "سبورة": "blackboard",
            "تمرين": "exercise",
            
            # Tunisian context
            "تونس": "Tunisia",
            "دينار": "Tunisian dinar",
            "زيتون": "olive tree",
            "تمور": "dates",
            "بحر": "Mediterranean sea",
            "صحراء": "Sahara desert",
            "سوق": "market",
            "مدينة": "city",
        }
        
        # Simple translation (for MVP)
        english_prompt = arabic_prompt
        for ar, en in translation_map.items():
            if ar in arabic_prompt:
                english_prompt = english_prompt.replace(ar, en)
        
        # If no translation found, return original
        if english_prompt == arabic_prompt:
            # Try to extract key concepts
            words = arabic_prompt.split()
            key_words = [w for w in words if len(w) > 3][:3]
            english_prompt = f"educational illustration about {', '.join(key_words)}"
        
        return english_prompt
    
    def _generate_seed(self, prompt: str, idx: int) -> int:
        """Generate deterministic seed from prompt and index"""
        seed_str = f"{prompt}_{idx}_{self.gen_config.seed or 42}"
        seed_hash = int(hashlib.md5(seed_str.encode()).hexdigest()[:8], 16)
        return seed_hash % (2**32 - 1)
    
    def _validate_image(self, image: Image.Image, min_size: int = 512) -> bool:
        """Validate generated image quality"""
        if image is None:
            return False
        
        # Check image dimensions
        if image.width < min_size or image.height < min_size:
            logger.warning(f"Image too small: {image.width}x{image.height}")
            return False
        
        # Check if image is mostly one color (generation failure)
        img_array = np.array(image)
        unique_colors = len(np.unique(img_array.reshape(-1, img_array.shape[2]), axis=0))
        
        if unique_colors < 10:  # Too few colors
            logger.warning(f"Image has too few colors: {unique_colors}")
            return False
        
        # Check for extreme values (all black/white)
        mean_brightness = np.mean(img_array)
        if mean_brightness < 10 or mean_brightness > 245:
            logger.warning(f"Image brightness extreme: {mean_brightness}")
            return False
        
        return True
    
    def _post_process_image(self, 
                           image: Image.Image, 
                           enhance_quality: bool = True) -> Image.Image:
        """Post-process image for educational use"""
        if not enhance_quality:
            return image
        
        try:
            # Enhance sharpness for educational clarity
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.2)
            
            # Slightly increase contrast for better visibility
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.1)
            
            # Add subtle border for professional look
            from PIL import ImageDraw
            draw = ImageDraw.Draw(image)
            border_color = (220, 220, 220)
            draw.rectangle([0, 0, image.width-1, image.height-1], 
                          outline=border_color, width=2)
            
        except Exception as e:
            logger.warning(f"Post-processing failed: {e}")
        
        return image
    
    def _generate_with_refiner(self, 
                              latents: torch.Tensor,
                              prompt: str,
                              negative_prompt: str,
                              num_inference_steps: int) -> Image.Image:
        """Generate image with refiner for better quality"""
        if self.refiner is None:
            raise ValueError("Refiner not loaded")
        
        # Use the refiner pipeline
        image = self.refiner(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=latents,
            num_inference_steps=num_inference_steps,
            strength=0.3,  # Refinement strength
            guidance_scale=self.gen_config.guidance_scale
        ).images[0]
        
        return image
    
    def generate_single_image(self,
                             prompt: str,
                             output_path: Optional[Path] = None,
                             subject: str = None,
                             style: str = "educational",
                             add_tunisian: bool = True,
                             quality: Optional[ImageQuality] = None,
                             seed: Optional[int] = None) -> Image.Image:
        """
        Generate a single enhanced educational image
        """
        # Load pipeline if needed
        self._load_pipeline()
        
        # Determine quality settings
        if quality is None:
            quality = self.gen_config.quality
        
        num_steps = self.gen_config.default_steps[quality]
        width, height = self.gen_config.default_size[quality]
        
        # Generate seed if not provided
        if seed is None:
            seed = self._generate_seed(prompt, 0)
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        
        # Enhance prompt
        enhanced_prompt = self._enhance_prompt(
            prompt, subject, style, add_tunisian
        )
        
        # Convert Arabic to English if needed
        if any('\u0600' <= c <= '\u06FF' for c in enhanced_prompt):  # Check for Arabic chars
            enhanced_prompt = self._arabic_to_english_prompt(enhanced_prompt)
        
        logger.info(f"Generating image: {enhanced_prompt[:100]}...")
        
        with self._memory_context():
            try:
                # Generate image
                start_time = time.time()
                
                # Generate with base model
                result = self.pipeline(
                    prompt=enhanced_prompt,
                    negative_prompt=self.prompt_config.negative_prompt,
                    width=width,
                    height=height,
                    num_inference_steps=num_steps,
                    guidance_scale=self.gen_config.guidance_scale,
                    generator=generator,
                    output_type="latent" if self.gen_config.use_refiner else "pil"
                )
                
                # Use refiner if enabled
                if self.gen_config.use_refiner and self.refiner:
                    image = self._generate_with_refiner(
                        result.images[0],
                        enhanced_prompt,
                        self.prompt_config.negative_prompt,
                        num_steps // 2  # Fewer steps for refinement
                    )
                else:
                    image = result.images[0]
                
                generation_time = time.time() - start_time
                logger.info(f"Generated in {generation_time:.2f} seconds")
                
                # Validate and post-process
                if self._validate_image(image):
                    image = self._post_process_image(image, enhance_quality=True)
                    
                    # Save if output path provided
                    if output_path:
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                        image.save(output_path, quality=95, optimize=True)
                        logger.info(f"Saved to: {output_path}")
                    
                    return image
                else:
                    logger.error("Generated image failed validation")
                    raise ValueError("Image generation failed quality check")
                
            except torch.cuda.OutOfMemoryError:
                logger.error("CUDA out of memory, trying with reduced settings")
                # Fallback to lower quality
                return self._generate_with_reduced_settings(
                    prompt, output_path, subject, style, add_tunisian
                )
            except Exception as e:
                logger.error(f"Image generation failed: {e}")
                raise
    
    def _generate_with_reduced_settings(self, *args, **kwargs) -> Image.Image:
        """Generate image with reduced settings to save memory"""
        # Save original settings
        original_quality = self.gen_config.quality
        original_batch = self.gen_config.batch_size
        
        try:
            # Reduce settings
            self.gen_config.quality = ImageQuality.DRAFT
            self.gen_config.batch_size = 1
            
            # Clear cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return self.generate_single_image(*args, **kwargs)
            
        finally:
            # Restore original settings
            self.gen_config.quality = original_quality
            self.gen_config.batch_size = original_batch
    
    def generate_batch_images(self,
                             prompts: List[str],
                             output_dir: Union[str, Path],
                             subjects: Optional[List[str]] = None,
                             styles: Optional[List[str]] = None,
                             quality: Optional[ImageQuality] = None,
                             progress_callback = None) -> List[Path]:
        """
        Generate multiple images in optimized batches
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        generated_paths = []
        
        # Prepare batch parameters
        batch_size = min(self.gen_config.batch_size, len(prompts))
        
        # Process in batches
        for batch_start in tqdm(range(0, len(prompts), batch_size),
                               desc="Generating images", unit="batch"):
            batch_end = min(batch_start + batch_size, len(prompts))
            batch_prompts = prompts[batch_start:batch_end]
            
            # Call progress callback
            if progress_callback:
                progress_callback(batch_start, len(prompts))
            
            # Generate batch
            for i, prompt in enumerate(batch_prompts):
                idx = batch_start + i
                subject = subjects[idx] if subjects and idx < len(subjects) else None
                style = styles[idx] if styles and idx < len(styles) else "educational"
                
                # Generate unique filename
                filename = f"scene_{idx:03d}_{hashlib.md5(prompt.encode()).hexdigest()[:8]}.jpg"
                output_file = output_path / filename
                
                # Check cache
                cache_key = f"{prompt}_{subject}_{style}_{quality}"
                if cache_key in self.image_cache and self.image_cache[cache_key].exists():
                    cached_path = self.image_cache[cache_key]
                    logger.info(f"Using cached image: {cached_path}")
                    generated_paths.append(cached_path)
                    continue
                
                # Check if file already exists
                if output_file.exists():
                    logger.info(f"Skipping existing image: {output_file}")
                    generated_paths.append(output_file)
                    self.image_cache[cache_key] = output_file
                    continue
                
                try:
                    # Generate image
                    image = self.generate_single_image(
                        prompt=prompt,
                        output_path=output_file,
                        subject=subject,
                        style=style,
                        add_tunisian=True,
                        quality=quality,
                        seed=self._generate_seed(prompt, idx)
                    )
                    
                    # Add to cache
                    self.image_cache[cache_key] = output_file
                    generated_paths.append(output_file)
                    
                except Exception as e:
                    logger.error(f"Failed to generate image for prompt {idx}: {e}")
                    # Create placeholder
                    placeholder = self._create_placeholder(prompt, idx, output_file)
                    generated_paths.append(placeholder)
            
            # Clear memory between batches
            with self._memory_context():
                pass
        
        return generated_paths
    
    def _create_placeholder(self, 
                           prompt: str, 
                           idx: int, 
                           output_path: Path) -> Path:
        """Create educational placeholder image"""
        from PIL import Image, ImageDraw, ImageFont
        
        # Create simple educational placeholder
        width, height = self.gen_config.default_size[self.gen_config.quality]
        img = Image.new('RGB', (width, height), color=(240, 248, 255))
        draw = ImageDraw.Draw(img)
        
        # Add grid background
        grid_size = 50
        for x in range(0, width, grid_size):
            draw.line([(x, 0), (x, height)], fill=(220, 220, 240), width=1)
        for y in range(0, height, grid_size):
            draw.line([(0, y), (width, y)], fill=(220, 220, 240), width=1)
        
        # Try to load Arabic font
        try:
            font_large = ImageFont.truetype("arial.ttf", 48)
            font_small = ImageFont.truetype("arial.ttf", 24)
        except:
            font_large = ImageFont.load_default()
            font_small = ImageFont.load_default()
        
        # Add text
        title = f"المشهد {idx + 1}"
        draw.text((width//2, height//2 - 50), title, 
                 fill=(30, 30, 30), font=font_large, anchor="mm")
        
        prompt_preview = prompt[:100] + "..." if len(prompt) > 100 else prompt
        draw.text((width//2, height//2 + 50), f"عنوان: {prompt_preview}", 
                 fill=(100, 100, 100), font=font_small, anchor="mm")
        draw.text((width//2, height//2 + 100), "رسم توضيحي تعليمي", 
                 fill=(100, 100, 100), font=font_small, anchor="mm")
        
        # Save placeholder
        img.save(output_path, quality=85)
        logger.warning(f"Created placeholder: {output_path}")
        
        return output_path
    
    def generate_from_storyboard(self,
                                storyboard: List[Dict],
                                output_dir: Union[str, Path],
                                progress_callback = None) -> List[Path]:
        """
        Generate images from storyboard with enhanced prompts
        """
        # Extract prompts from storyboard
        prompts = []
        subjects = []
        styles = []
        
        for item in storyboard:
            prompt = item.get("visual_prompt", item.get("description", ""))
            subject = item.get("subject", None)
            style = item.get("style", "educational")
            
            prompts.append(prompt)
            subjects.append(subject)
            styles.append(style)
        
        # Generate images
        return self.generate_batch_images(
            prompts=prompts,
            output_dir=output_dir,
            subjects=subjects,
            styles=styles,
            quality=self.gen_config.quality,
            progress_callback=progress_callback
        )
    
    def unload_model(self):
        """Unload model from memory"""
        self.pipeline = None
        self.refiner = None
        self.is_loaded = False
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        
        gc.collect()
        logger.info("Model unloaded from memory")

# Utility functions for Streamlit integration
def create_sdxl_ui():
    """Create Streamlit UI for SDXL configuration"""
    import streamlit as st
    
    st.title("🎨 SDXL Image Generator Configuration")
    
    with st.expander("Generation Settings"):
        col1, col2 = st.columns(2)
        
        with col1:
            quality = st.selectbox(
                "Quality",
                [q.name for q in ImageQuality],
                index=1  # STANDARD
            )
            steps = st.slider("Inference Steps", 15, 50, 25)
            
        with col2:
            guidance = st.slider("Guidance Scale", 1.0, 20.0, 7.5, 0.5)
            seed = st.number_input("Seed", value=42, help="-1 for random")
    
    with st.expander("GPU Optimization"):
        use_gpu = st.checkbox("Use GPU", value=True)
        use_refiner = st.checkbox("Use Refiner", value=True)
        memory_limit = st.slider("VRAM Limit (MB)", 1000, 8000, 7000)
    
    with st.expander("Educational Enhancements"):
        style = st.selectbox(
            "Style",
            ["educational", "mathematical", "scientific", "historical", "tunisian"]
        )
        add_tunisian = st.checkbox("Add Tunisian Context", value=True)
    
    return {
        "quality": ImageQuality[quality],
        "steps": steps,
        "guidance_scale": guidance,
        "seed": seed if seed >= 0 else None,
        "use_gpu": use_gpu,
        "use_refiner": use_refiner,
        "memory_limit": memory_limit,
        "style": style,
        "add_tunisian": add_tunisian
    }

# Example usage
if __name__ == "__main__":
    # Test the enhanced generator
    generator = EnhancedSDXLImageGenerator()
    
    # Test prompt
    test_prompt = "شرح الكسور العادية في الرياضيات"
    
    # Generate single image
    output_path = Path("test_output") / "test_image.jpg"
    output_path.parent.mkdir(exist_ok=True)
    
    try:
        image = generator.generate_single_image(
            prompt=test_prompt,
            output_path=output_path,
            subject="رياضيات",
            style="educational",
            add_tunisian=True,
            quality=ImageQuality.STANDARD
        )
        
        print(f"✅ Generated: {output_path}")
        print(f"   Size: {image.size}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
    
    finally:
        # Cleanup
        generator.unload_model()