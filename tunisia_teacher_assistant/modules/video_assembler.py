"""
Enhanced Video Composition with RTX 4060 acceleration, Arabic support,
and educational video optimizations
"""

import os
import tempfile
import logging
import json
from typing import List, Optional, Tuple, Dict, Union
from pathlib import Path
from dataclasses import dataclass
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from enum import Enum

# Enhanced imports with fallbacks
try:
    import torch
    import torchvision.io as tvio
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False

# Primary imports with version checking
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from moviepy.editor import (
    ImageClip, AudioFileClip, concatenate_videoclips, 
    CompositeVideoClip, ColorClip, TextClip
)
from moviepy.video.fx import resize, fadein, fadeout
import moviepy.video.fx.all as vfx

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Enums for better type safety
class VideoResolution(Enum):
    SD = (640, 360)
    HD = (1280, 720)
    FULL_HD = (1920, 1080)
    PORTRAIT_HD = (720, 1280)  # For mobile viewing
    
class TransitionType(Enum):
    FADE = "fade"
    CROSSFADE = "crossfade"
    SLIDE_LEFT = "slide_left"
    SLIDE_RIGHT = "slide_right"
    SLIDE_UP = "slide_up"
    SLIDE_DOWN = "slide_down"
    ZOOM = "zoom"
    DISSOLVE = "dissolve"
    NONE = "none"

class TextAlignment(Enum):
    CENTER = "center"
    RIGHT = "right"  # For Arabic
    LEFT = "left"
    TOP = "top"
    BOTTOM = "bottom"

# Data classes for configuration
@dataclass
class VideoConfig:
    """Configuration for video generation"""
    resolution: VideoResolution = VideoResolution.HD
    fps: int = 24
    background_color: Tuple[int, int, int] = (240, 248, 255)  # Alice Blue (educational)
    text_color: Tuple[int, int, int] = (30, 30, 30)  # Dark gray for readability
    title_duration: float = 3.0
    end_card_duration: float = 3.0
    min_scene_duration: float = 2.0
    max_scene_duration: float = 5.0
    transition_duration: float = 0.5
    background_music_volume: float = 0.3
    enable_hardware_acceleration: bool = True
    output_format: str = "mp4"
    codec: str = "libx264"
    audio_codec: str = "aac"
    bitrate: str = "5000k"
    preset: str = "medium"
    
@dataclass
class TunisianTheme:
    """Tunisian educational theme configuration"""
    title_arabic: str = "مساعد المعلمة التونسية"
    end_arabic: str = "شكراً للمتابعة\nإلى اللقاء في الدرس القادم"
    title_french: str = "Assistant Enseignant Tunisien"
    end_french: str = "Merci de votre attention\nÀ la prochaine leçon"
    colors: Dict = None
    
    def __post_init__(self):
        if self.colors is None:
            self.colors = {
                "primary": (193, 39, 45),  # Tunisian red
                "secondary": (255, 255, 255),  # White
                "accent": (0, 122, 61),  # Green
                "background": (240, 248, 255),  # Light blue background
                "text": (30, 30, 30)  # Dark text
            }

class EnhancedVideoComposition:
    """
    Enhanced video composition with RTX 4060 acceleration,
    Arabic support, and educational optimizations
    """
    
    def __init__(self, 
                 output_dir: Union[str, Path] = "output",
                 config: Optional[VideoConfig] = None,
                 theme: Optional[TunisianTheme] = None):
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)
        
        self.config = config or VideoConfig()
        self.theme = theme or TunisianTheme()
        
        # Temporary workspace for intermediate files
        self.temp_dir = None
        
        # Check for hardware acceleration
        self.hardware_acceleration = self._check_hardware_acceleration()
        
        # Load Arabic font
        self.arabic_font = self._load_arabic_font()
        
        # Initialize progress tracking
        self.progress_callback = None
        
        logger.info(f"VideoComposition initialized with {self.config.resolution.name} resolution")
        if self.hardware_acceleration:
            logger.info("✅ Hardware acceleration available")
    
    def _check_hardware_acceleration(self) -> bool:
        """Check if hardware acceleration is available"""
        if not self.config.enable_hardware_acceleration:
            return False
        
        # Check for NVIDIA GPU
        if TORCH_AVAILABLE and torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"GPU detected: {gpu_name}")
            
            # Check for NVENC support (RTX 4060 has 8th gen NVENC)
            if "RTX" in gpu_name or "GeForce" in gpu_name:
                # Check for ffmpeg with NVENC
                try:
                    import subprocess
                    result = subprocess.run(
                        ["ffmpeg", "-encoders"],
                        capture_output=True,
                        text=True
                    )
                    if "h264_nvenc" in result.stdout:
                        logger.info("✅ NVIDIA NVENC hardware encoder available")
                        return True
                except:
                    pass
        
        return False
    
    def _load_arabic_font(self) -> Optional[ImageFont.FreeTypeFont]:
        """Load Arabic font with fallbacks"""
        font_paths = [
            # Common Arabic fonts on different systems
            "/usr/share/fonts/truetype/arabic/Amiri-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "assets/fonts/arabic/Amiri-Regular.ttf",
            "assets/fonts/arabic/DroidNaskh-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",  # Windows Arabic support
            "/System/Library/Fonts/Supplemental/Arial.ttf",  # macOS
        ]
        
        for font_path in font_paths:
            if Path(font_path).exists():
                try:
                    # Load with different sizes for different uses
                    return {
                        "large": ImageFont.truetype(font_path, 72),
                        "medium": ImageFont.truetype(font_path, 48),
                        "small": ImageFont.truetype(font_path, 32),
                        "title": ImageFont.truetype(font_path, 96)
                    }
                except Exception as e:
                    logger.warning(f"Failed to load font {font_path}: {e}")
        
        logger.warning("No Arabic font found, using default")
        return None
    
    @contextmanager
    def temporary_workspace(self):
        """Context manager for temporary files"""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.temp_dir = Path(temp_dir)
            try:
                yield self.temp_dir
            finally:
                self.temp_dir = None
    
    def create_arabic_text_image(self, 
                                text: str, 
                                size: Optional[Tuple[int, int]] = None,
                                bg_color: Optional[Tuple[int, int, int]] = None,
                                text_color: Optional[Tuple[int, int, int]] = None,
                                alignment: TextAlignment = TextAlignment.CENTER,
                                add_shadow: bool = True) -> Path:
        """
        Create Arabic text image with proper RTL support
        """
        if size is None:
            size = self.config.resolution.value
        
        if bg_color is None:
            bg_color = self.theme.colors["background"]
        
        if text_color is None:
            text_color = self.theme.colors["text"]
        
        # Create image with educational background
        img = Image.new('RGB', size, color=bg_color)
        draw = ImageDraw.Draw(img)
        
        # Add subtle gradient or pattern for educational look
        self._add_educational_background(img)
        
        # Split text into lines for Arabic
        lines = text.split('\n')
        
        # Calculate positions for Arabic text (RTL)
        font = self.arabic_font["large"] if self.arabic_font else ImageFont.load_default()
        
        # Get text bounding boxes
        line_heights = []
        for line in lines:
            bbox = draw.textbbox((0, 0), line, font=font)
            line_heights.append(bbox[3] - bbox[1])
        
        total_height = sum(line_heights) + (len(lines) - 1) * 20  # 20px spacing
        
        # Draw each line with proper Arabic alignment
        y = (size[1] - total_height) // 2
        
        for i, line in enumerate(lines):
            # Calculate x position based on alignment
            if alignment == TextAlignment.RIGHT:
                bbox = draw.textbbox((0, 0), line, font=font)
                text_width = bbox[2] - bbox[0]
                x = size[0] - text_width - 50  # 50px margin
            elif alignment == TextAlignment.CENTER:
                bbox = draw.textbbox((0, 0), line, font=font)
                text_width = bbox[2] - bbox[0]
                x = (size[0] - text_width) // 2
            else:  # LEFT
                x = 50  # 50px margin
            
            # Draw text shadow for better readability
            if add_shadow:
                draw.text((x + 2, y + 2), line, font=font, fill=(0, 0, 0, 128))
            
            # Draw main text
            draw.text((x, y), line, font=font, fill=text_color)
            
            y += line_heights[i] + 20
        
        # Add Tunisian decorative elements
        self._add_tunisian_decoration(img)
        
        # Save to temporary file
        temp_path = self.temp_dir / f"text_{hash(text) & 0xFFFFFFFF}.png"
        img.save(temp_path, quality=95)
        
        return temp_path
    
    def _add_educational_background(self, img: Image.Image):
        """Add subtle educational background pattern"""
        draw = ImageDraw.Draw(img, 'RGBA')
        width, height = img.size
        
        # Add subtle grid for mathematical/educational look
        grid_size = 50
        for x in range(0, width, grid_size):
            draw.line([(x, 0), (x, height)], fill=(200, 200, 220, 30), width=1)
        for y in range(0, height, grid_size):
            draw.line([(0, y), (width, y)], fill=(200, 200, 220, 30), width=1)
        
        # Add corner decorations
        corner_size = 100
        draw.rectangle([(0, 0), (corner_size, 5)], fill=self.theme.colors["primary"])
        draw.rectangle([(0, 0), (5, corner_size)], fill=self.theme.colors["primary"])
        draw.rectangle([(width - corner_size, 0), (width, 5)], fill=self.theme.colors["primary"])
        draw.rectangle([(width - 5, 0), (width, corner_size)], fill=self.theme.colors["primary"])
        draw.rectangle([(0, height - 5), (corner_size, height)], fill=self.theme.colors["primary"])
        draw.rectangle([(0, height - corner_size), (5, height)], fill=self.theme.colors["primary"])
        draw.rectangle([(width - corner_size, height - 5), (width, height)], fill=self.theme.colors["primary"])
        draw.rectangle([(width - 5, height - corner_size), (width, height)], fill=self.theme.colors["primary"])
    
    def _add_tunisian_decoration(self, img: Image.Image):
        """Add Tunisian decorative elements"""
        draw = ImageDraw.Draw(img, 'RGBA')
        width, height = img.size
        
        # Add Tunisian star and crescent in corners (simplified)
        crescent_color = self.theme.colors["primary"]
        
        # Top-left crescent
        draw.arc([10, 10, 60, 60], 30, 330, fill=crescent_color, width=3)
        # Top-right star
        self._draw_star(draw, width - 40, 40, 15, crescent_color)
        # Bottom-left star
        self._draw_star(draw, 40, height - 40, 15, crescent_color)
        # Bottom-right crescent
        draw.arc([width - 60, height - 60, width - 10, height - 10], 
                210, 150, fill=crescent_color, width=3)
    
    def _draw_star(self, draw, x, y, size, color):
        """Draw a simple 5-pointed star"""
        points = []
        for i in range(5):
            angle = 2 * np.pi * i / 5 - np.pi / 2
            r = size if i % 2 == 0 else size / 2
            points.append((x + r * np.cos(angle), y + r * np.sin(angle)))
        
        # Draw star
        for i in range(5):
            draw.line([points[i], points[(i + 2) % 5]], fill=color, width=2)
    
    def calculate_scene_durations(self, 
                                 image_paths: List[Path],
                                 audio_duration: float,
                                 script_complexity: Optional[List[float]] = None) -> List[float]:
        """
        Calculate optimal scene durations based on content complexity
        """
        total_content_duration = max(
            audio_duration - self.config.title_duration - self.config.end_card_duration,
            len(image_paths) * self.config.min_scene_duration
        )
        
        if script_complexity and len(script_complexity) == len(image_paths):
            # Weight durations based on script complexity
            total_complexity = sum(script_complexity)
            durations = []
            for complexity in script_complexity:
                base_duration = total_content_duration * (complexity / total_complexity)
                # Clamp to min/max
                duration = max(self.config.min_scene_duration,
                             min(self.config.max_scene_duration, base_duration))
                durations.append(duration)
            
            # Adjust to match total
            current_total = sum(durations)
            if current_total != total_content_duration:
                factor = total_content_duration / current_total
                durations = [d * factor for d in durations]
        else:
            # Equal distribution with variation
            avg_duration = total_content_duration / len(image_paths)
            durations = []
            
            # Add some variation for natural flow
            for i in range(len(image_paths)):
                variation = 0.2 * avg_duration * (np.sin(i) + 1) / 2  # Smooth variation
                duration = avg_duration + variation
                duration = max(self.config.min_scene_duration,
                             min(self.config.max_scene_duration, duration))
                durations.append(duration)
            
            # Normalize
            current_total = sum(durations)
            if current_total != total_content_duration:
                factor = total_content_duration / current_total
                durations = [d * factor for d in durations]
        
        return durations
    
    def create_transition(self, 
                         clip1: ImageClip, 
                         clip2: ImageClip,
                         transition_type: TransitionType = TransitionType.FADE,
                         duration: float = None) -> ImageClip:
        """Create sophisticated transitions between scenes"""
        if duration is None:
            duration = self.config.transition_duration
        
        if transition_type == TransitionType.FADE:
            clip1 = fadeout(clip1, duration)
            clip2 = fadein(clip2, duration)
            return concatenate_videoclips([clip1, clip2])
        
        elif transition_type == TransitionType.CROSSFADE:
            # Already handled by MoviePy's crossfadein/out
            return concatenate_videoclips([clip1, clip2], 
                                        padding=-duration,
                                        method="compose")
        
        elif transition_type == TransitionType.SLIDE_LEFT:
            # Slide left transition
            clip2 = clip2.set_position(lambda t: (t/duration * clip2.w, 0))
            return CompositeVideoClip([clip1, clip2.set_start(clip1.duration - duration)])
        
        elif transition_type == TransitionType.ZOOM:
            # Zoom transition
            clip1 = clip1.fx(vfx.resize, lambda t: 1 + 0.5 * t / duration)
            clip2 = clip2.fx(vfx.resize, lambda t: 1.5 - 0.5 * t / duration)
            return concatenate_videoclips([clip1, clip2])
        
        else:
            # Default crossfade
            return concatenate_videoclips([clip1, clip2])
    
    def optimize_images_for_video(self, image_paths: List[Path], target_resolution: Tuple[int, int]) -> List[Path]:
        """Optimize images for video (resize, compress, etc.)"""
        optimized_paths = []
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            from functools import partial
            
            optimize_func = partial(self._optimize_single_image, target_resolution=target_resolution)
            optimized_paths = list(executor.map(optimize_func, enumerate(image_paths)))
        
        return [Path(p) for p in optimized_paths]
    
    def _optimize_single_image(self, data: Tuple[int, Path], target_resolution: Tuple[int, int]) -> str:
        """Optimize a single image for video"""
        idx, image_path = data
        
        try:
            img = Image.open(image_path)
            
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Resize to target resolution while maintaining aspect ratio
            img.thumbnail(target_resolution, Image.Resampling.LANCZOS)
            
            # Create new image with target resolution
            new_img = Image.new('RGB', target_resolution, color=self.theme.colors["background"])
            
            # Paste resized image centered
            x = (target_resolution[0] - img.width) // 2
            y = (target_resolution[1] - img.height) // 2
            new_img.paste(img, (x, y))
            
            # Apply slight sharpening for better video quality
            new_img = new_img.filter(ImageFilter.UnsharpMask(radius=1, percent=50, threshold=0))
            
            # Save optimized image
            output_path = self.temp_dir / f"optimized_{idx:04d}.jpg"
            new_img.save(output_path, 'JPEG', quality=90, optimize=True)
            
            return str(output_path)
            
        except Exception as e:
            logger.error(f"Failed to optimize image {image_path}: {e}")
            return str(image_path)  # Return original as fallback
    
    def generate_title_card(self, lesson_topic: str, subject: str, language: str = "ar") -> Path:
        """Generate educational title card in Arabic/French"""
        if language == "ar":
            title_text = f"{self.theme.title_arabic}\n\n{subject}\n{lesson_topic}"
        else:
            title_text = f"{self.theme.title_french}\n\n{subject}\n{lesson_topic}"
        
        return self.create_arabic_text_image(
            text=title_text,
            bg_color=self.theme.colors["primary"],
            text_color=self.theme.colors["secondary"],
            alignment=TextAlignment.CENTER,
            add_shadow=True
        )
    
    def generate_end_card(self, language: str = "ar") -> Path:
        """Generate end card with Tunisian theme"""
        if language == "ar":
            end_text = self.theme.end_arabic
        else:
            end_text = self.theme.end_french
        
        return self.create_arabic_text_image(
            text=end_text,
            bg_color=self.theme.colors["accent"],
            text_color=self.theme.colors["secondary"],
            alignment=TextAlignment.CENTER,
            add_shadow=True
        )
    
    def assemble_video_with_hardware(self,
                                    image_paths: List[Path],
                                    audio_path: Path,
                                    scene_durations: List[float],
                                    output_filename: str = "final_lesson.mp4") -> Optional[Path]:
        """
        Hardware-accelerated video assembly using NVIDIA NVENC
        """
        if not self.hardware_acceleration:
            logger.warning("Hardware acceleration not available, falling back to software")
            return None
        
        try:
            import subprocess
            import tempfile
            
            # Create list file for ffmpeg
            list_file = self.temp_dir / "images.txt"
            with open(list_file, 'w') as f:
                for img_path, duration in zip(image_paths, scene_durations):
                    f.write(f"file '{img_path}'\n")
                    f.write(f"duration {duration}\n")
                # Last image needs to be duplicated without duration
                f.write(f"file '{image_paths[-1]}'\n")
            
            # Build ffmpeg command with NVENC
            output_path = self.output_dir / output_filename
            
            cmd = [
                'ffmpeg', '-y',
                '-f', 'concat',
                '-safe', '0',
                '-i', str(list_file),
                '-i', str(audio_path),
                '-c:v', 'h264_nvenc',  # NVIDIA hardware encoder
                '-preset', 'p7',  # RTX 4060 optimized preset
                '-tune', 'hq',
                '-cq', '18',  # Constant quality mode
                '-b:v', '0',
                '-rc', 'vbr',
                '-c:a', 'aac',
                '-b:a', '192k',
                '-pix_fmt', 'yuv420p',
                '-r', str(self.config.fps),
                '-vf', f'scale={self.config.resolution.value[0]}:{self.config.resolution.value[1]}:force_original_aspect_ratio=decrease,pad={self.config.resolution.value[0]}:{self.config.resolution.value[1]}:(ow-iw)/2:(oh-ih)/2',
                '-shortest',
                str(output_path)
            ]
            
            logger.info(f"Running hardware encoding: {' '.join(cmd)}")
            
            # Execute with progress reporting
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                bufsize=1
            )
            
            # Parse ffmpeg output for progress
            for line in process.stdout:
                if 'frame=' in line:
                    if self.progress_callback:
                        self.progress_callback(line.strip())
            
            process.wait()
            
            if process.returncode == 0:
                logger.info(f"Hardware encoding successful: {output_path}")
                return output_path
            else:
                logger.error(f"Hardware encoding failed with code {process.returncode}")
                return None
                
        except Exception as e:
            logger.error(f"Hardware encoding error: {e}")
            return None
    
    def assemble_video(self,
                      image_paths: List[Path],
                      audio_path: Path,
                      output_filename: str = "final_lesson.mp4",
                      lesson_topic: str = "",
                      subject: str = "",
                      language: str = "ar",
                      script_complexity: Optional[List[float]] = None,
                      transition_sequence: