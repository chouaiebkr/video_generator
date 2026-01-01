import streamlit as st
import os
from modules.script_generator import NanoBananaTextEncoder
from modules.storyboard_generator import DynamicStoryboardGenerator
from modules.image_manager import SDXLImageGenerator
from modules.audio_generator import AudioGenerator
from modules.video_assembler import VideoComposition

st.set_page_config(page_title="Tunisia Teacher Assistant", layout="wide")

st.title("🇹🇳 Tunisia Teacher Assistant Video Generator")

# Initialize modules
# Paths are relative to where app.py is run
CONFIG_DIR = "config"
TEACHER_PROFILE = os.path.join(CONFIG_DIR, "teacher_profile.json")
SUBJECT_TEMPLATES = os.path.join(CONFIG_DIR, "subject_templates.json")
IMAGE_MAPPING = os.path.join(CONFIG_DIR, "image_mapping.json")

# Sidebar inputs
st.sidebar.header("Lesson Configuration")
subject = st.sidebar.selectbox("Subject", ["Math", "History", "Science"])
topic = st.sidebar.text_input("Topic", "Introduction")

if st.sidebar.button("Generate Video"):
    with st.status("Generating Lesson...", expanded=True) as status:
        
        # 1. Nano Banana Text Encoder
        st.write("📝 Generating Script (Nano Banana Encoder)...")
        text_encoder = NanoBananaTextEncoder(TEACHER_PROFILE, SUBJECT_TEMPLATES)
        script = text_encoder.generate_script(subject, topic)
        st.subheader("Generated Script")
        st.text_area("Script", script, height=200)
        
        # 2. Dynamic Storyboard
        st.write("🎨 Creating Storyboard...")
        scenes = text_encoder.encode_for_storyboard(script)
        storyboard_gen = DynamicStoryboardGenerator(IMAGE_MAPPING)
        storyboard = storyboard_gen.generate_storyboard(scenes)
        st.json(storyboard)
        
        # 3. SDXL Generation
        st.write("🖼️ Generating Keyframes (SDXL)...")
        # Enable GPU for true generation now that module is active
        # WARNING: First run will download several GBs of weights
        image_gen = SDXLImageGenerator(use_gpu=True) 
        image_paths = image_gen.generate_images(storyboard)
        
        # Display generated images
        cols = st.columns(len(image_paths) if image_paths else 1)
        for i, img_path in enumerate(image_paths):
            cols[i % len(cols)].image(img_path, caption=f"Scene {i}")

        # 4. Audio Generation
        st.write("🗣️ Generating Audio...")
        audio_gen = AudioGenerator()
        # Strip simple formatting for TTS
        tts_text = script.replace('\n', ' ') 
        narration_path = audio_gen.generate_narration(tts_text)
        
        # Mix with background music (Placeholder path for now)
        # In a real app, user might upload music or select from library
        st.write("🎵 Mixing Background Music...")
        # Assuming we might put a file there later, or it will fallback to just narration
        mixed_audio_path = audio_gen.add_background_music(narration_path, "assets/music/uplifting.mp3")
        
        st.audio(mixed_audio_path)
        
        # 5. Video Assembly
        st.write("🎬 Assembling Final Video...")
        video_assembler = VideoComposition()
        final_video_path = video_assembler.assemble_video(image_paths, mixed_audio_path)
        
        if final_video_path:
            st.success("Video Generated Successfully!")
            st.video(final_video_path)
        else:
            st.error("Failed to generate video.")
            
        status.update(label="Generation Complete!", state="complete", expanded=False)

st.sidebar.markdown("---")
st.sidebar.info("Powered by Nano Banana & SDXL")
