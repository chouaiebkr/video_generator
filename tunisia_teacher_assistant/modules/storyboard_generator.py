import json

class DynamicStoryboardGenerator:
    """
    Generates visual prompts for each scene in the script.
    """
    def __init__(self, image_mapping_path):
        with open(image_mapping_path, 'r', encoding='utf-8') as f:
            self.image_mapping = json.load(f)

    def generate_storyboard(self, scenes):
        """
        Converts text scenes into rich visual prompts for SDXL.
        """
        storyboard = []
        
        # Base style modifiers for consistency
        base_style = "hyperrealistic, 8k, cinematic lighting, educational illustration style, vibrant colors"
        negative_prompt = "text, watermark, blurry, distorted, sketch"

        for i, scene_text in enumerate(scenes):
            # 1. Analyze scene content for keywords
            content_keywords = []
            
            # Simple keyword matching from mapping
            matched_asset = None
            for key, assets in self.image_mapping.items():
                if key in scene_text.lower():
                    matched_asset = key.replace('_', ' ')
                    content_keywords.append(matched_asset)
            
            # 2. Construct the visual prompt
            if matched_asset:
                # Specific scene focus
                prompt_subject = f"A close-up highly detailed shot of {matched_asset}"
            else:
                # Generic fallback context
                prompt_subject = "A friendly Tunisian teacher explaining a concept in a modern bright classroom"

            # 3. Assemble full prompt
            visual_prompt = f"{prompt_subject}, {base_style}. Context: {scene_text[:50]}..."
            
            storyboard.append({
                "scene_index": i,
                "text": scene_text,
                "visual_prompt": visual_prompt,
                "negative_prompt": negative_prompt
            })
            
        return storyboard
