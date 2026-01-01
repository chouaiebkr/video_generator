from gtts import gTTS
import os

class AudioGenerator:
    """
    Handles Text-to-Speech generation and background music overlay.
    """
    def __init__(self, output_dir="assets/audio"):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def generate_narration(self, script_text, lang='ar'):
        """
        Generates TTS audio from the script.
        Lang 'ar' for Arabic.
        """
        # Note: gTTS 'ar' might be standard Arabic. 
        # For Tunisian, we might need specific services or phoneme tweaking, 
        # but sticking to gTTS for MVP requirement.
        
        print(f"Generating audio for script: {script_text[:50]}...")
        tts = gTTS(text=script_text, lang=lang, slow=False)
        filename = os.path.join(self.output_dir, "narration.mp3")
        tts.save(filename)
        return filename

    def add_background_music(self, narration_path, music_path=None):
        """
        Mixes narration with background music using pydub.
        """
        try:
            from pydub import AudioSegment
            
            # Load narration
            narration = AudioSegment.from_file(narration_path)
            
            # Load music (or use silent track if None/Missing logic for now)
            # For this demo, we'll generate a silent track if music missing to prevent crash,
            # or try to load a placeholder.
            if music_path and os.path.exists(music_path):
                music = AudioSegment.from_file(music_path)
            else:
                # Create a simple generated background or fallback (silence/tone usually not good, just return narration)
                print("No background music found, returning narration only.")
                return narration_path

            # Adjust volume (Music lower than voice)
            music = music - 15  # Reduce by 15dB
            
            # Loop music if shorter than narration
            if len(music) < len(narration):
                loops = int(len(narration) / len(music)) + 1
                music = music * loops
            
            # Trim music to narration length + padding
            music = music[:len(narration) + 1000] # +1 sec fade out
            
            # Overlay
            final_mix = music.overlay(narration)
            
            output_path = os.path.join(self.output_dir, "final_mix.mp3")
            final_mix.export(output_path, format="mp3")
            
            return output_path

        except ImportError:
            print("pydub not installed, returning narration only.")
            return narration_path
        except Exception as e:
            print(f"Error mixing audio: {e}")
            return narration_path
