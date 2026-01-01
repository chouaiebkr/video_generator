import json
import random

class NanoBananaTextEncoder:
    """
    SPECIALIZED TEXT ENCODER FOR TUNISIAN EDUCATION CONTEXT.
    Generates scripts mixing Tunisian Arabic and French, using cultural references.
    """
    def __init__(self, teacher_profile_path, subject_templates_path):
        with open(teacher_profile_path, 'r', encoding='utf-8') as f:
            self.teacher_profile = json.load(f)
        with open(subject_templates_path, 'r', encoding='utf-8') as f:
            self.subject_templates = json.load(f)

    def generate_script(self, subject, topic):
        """
        Generates a script using the Hybrid System:
        1. Arabic Foundation: Create base content.
        2. Tunisian Fine-Tuner: Inject culture and dialect.
        """
        # Phase 1: Arabic Foundation (Modern Standard Arabic Base)
        # This ensures the core educational content is structurally sound.
        base_script = self._generate_arabic_foundation(subject, topic)
        
        # Phase 2: Tunisian Fine-Tuner (Context Injection)
        # This adds the local flavor, modifying the base script.
        final_script = self._apply_tunisian_finetuning(base_script, subject)
        
        return final_script

    def _generate_arabic_foundation(self, subject, topic):
        """
        Layer 1: Arabic Foundation.
        Generates the core educational message in clear, simple Arabic.
        """
        # In a real system, this would call an LLM with a strict "Modern Standard Arabic" prompt.
        # For MVP, we construct a structured MSA base.
        
        foundation = {
            "hook": f"اليوم سنتحدث عن موضوع مهم جداً: {topic}.",
            "core": f"{topic} هو مفهوم أساسي في مادة {subject}. يساعدنا على فهم العالم من حولنا.",
            "application": f"دعونا نرى مثالاً عملياً لـ {topic} في حياتنا.",
            "closing": "شكراً لانتباهكم، وأرجو أن تكونوا قد استفدتم."
        }
        return foundation

    def _apply_tunisian_finetuning(self, foundation, subject):
        """
        Layer 2: Tunisian Fine-Tuner.
        Injects Darija, French code-switching, and cultural context.
        """
        template = self.subject_templates.get(subject, {})
        greeting = self.teacher_profile.get("greeting_template", "Ahla bikom")
        closing = self.teacher_profile.get("closing_template", "Rabi m3akom")
        
        # Cultural Markers map standard Arabic to Tunisian phrases
        markers = {
            "مهم جداً": "mouhem barcha",
            "اليوم سنتحدث عن": "Il-youm bech nahkiw 3la",
            "يساعدنا على فهم": "y3awenna bech nefhmou",
            "دعونا نرى": "Hayya nchoufou",
            "شكراً لانتباهكم": "Ya3tikom essaha"
        }

        # Apply transformations
        hook = foundation["hook"]
        for msa, tun in markers.items():
            hook = hook.replace(msa, tun)

        core = foundation["core"]
        
        # Inject Subject-Specific Tunisian Examples
        examples = template.get("examples", [])
        example_text = ""
        if examples:
            selected_example = random.choice(examples)
            example_text = f"Mithal (Example): {selected_example}"

        # Construct Final Hybrid Script
        script_parts = [
            f"{greeting}!",
            f"{hook}",
            f"{core}", 
            f"Kif ma nqoulou fi Tounes: {example_text}", # Context injection
            f"{closing}"
        ]
        
        return "\n\n".join(script_parts)

    def encode_for_storyboard(self, script):
        """
        Extracts key scenes/concepts for the storyboard generator.
        Improved logic to identify distinct semantic blocks.
        """
        # Split by double newlines to capture paragraphs
        raw_scenes = [s.strip() for s in script.split('\n\n') if s.strip()]
        
        # Filter out very short lines (like greetings) if they aren't visual
        refined_scenes = []
        for scene in raw_scenes:
            if len(scene) > 10: # Minimum length to be a "visual" scene
                refined_scenes.append(scene)
        
        # Fallback if filtered too much
        if not refined_scenes:
            refined_scenes = raw_scenes

        return refined_scenes
