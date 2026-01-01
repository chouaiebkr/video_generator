import sys
import os

# Add project root to path
sys.path.append(os.path.abspath("."))

from modules.script_generator import NanoBananaTextEncoder
from modules.image_manager import EnhancedSDXLImageGenerator, GenerationConfig

def test_hybrid_flow():
    print("--- Starting Hybrid System Verification ---")
    
    # Initialization
    script_gen = NanoBananaTextEncoder(
        teacher_profile_path="config/teacher_profile.json",
        subject_templates_path="config/subject_templates.json"
    )
    image_gen = EnhancedSDXLImageGenerator()
    
    subject = "math"
    topic = "fractions (الكسور)"
    
    print(f"\n[Input] Subject: {subject}, Topic: {topic}")
    
    # 1. Arabic Foundation & 2. Tunisian Fine-Tuning
    print("\n--- Layer 1 & 2: Script Generation ---")
    script = script_gen.generate_script(subject, topic)
    print(f"Generated Script:\n{script}")
    
    # 3. Quality Checker: Prompt Enhancement
    print("\n--- Layer 3: Quality Checker (Prompt Engineering) ---")
    # Simulate extraction of a scene from the script
    base_scene = "A teacher explaining fractions using a delicious pizza"
    
    pixar_prompt = image_gen._enhance_prompt(
        base_prompt=base_scene,
        subject=subject,
        style="educational",
        add_tunisian=True
    )
    
    print(f"Original Scene: {base_scene}")
    print(f"Pixar-Juggernaut Enhanced Prompt:\n{pixar_prompt}")
    
    print("\n--- Verification Complete ---")

if __name__ == "__main__":
    test_hybrid_flow()
