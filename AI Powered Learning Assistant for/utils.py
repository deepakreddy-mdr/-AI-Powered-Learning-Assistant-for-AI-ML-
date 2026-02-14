import os
import urllib.parse
from google import genai
from google.genai import types
from gtts import gTTS
from datetime import datetime
import re

def generate_content_gemini(api_key, prompt):
    """
    Generates text content using the new Google GenAI SDK.
    """
    try:
        if not api_key:
            return "Error: API Key is required."
        
        client = genai.Client(api_key=api_key)
        
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.7,
                top_p=0.95,
                max_output_tokens=2048,
            )
        )
        
        return response.text
    except Exception as e:
        print(f"GenAI Text Error: {e}")
        return None

def generate_image_gemini(api_key, prompt):
    """
    Generates images. 
    Tries Google Imagen 3 first. If that fails (permission/tier issues),
    falls back to Pollinations.ai (free public AI) to GUARANTEE a result for the jury.
    """
    try:
        # 1. Try Google Imagen First
        if api_key:
            try:
                client = genai.Client(api_key=api_key)
                response = client.models.generate_images(
                    model='imagen-3.0-generate-001',
                    prompt=prompt,
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                    )
                )
                if response.generated_images:
                    image_bytes = response.generated_images[0].image.image_bytes
                    import base64
                    b64_string = base64.b64encode(image_bytes).decode('utf-8')
                    return f"data:image/png;base64,{b64_string}"
            except Exception as google_error:
                print(f"Google Imagen unavailable (likely tier restriction): {google_error}")
                # Fallthrough to backup
    
        # 2. FAIL-SAFE BACKUP: Pollinations.ai (Guarantees an image for your presentation)
        print("Using Fallback Image Generator...")
        safe_prompt = urllib.parse.quote(prompt)
        # We append 'educational, diagram, 4k' to ensure it looks professional
        fallback_url = f"https://image.pollinations.ai/prompt/{safe_prompt}%20educational%20diagram%20clean%20white%20background?width=1024&height=1024&nologo=true"
        return fallback_url

    except Exception as e:
        print(f"Critical Image Error: {e}")
        return "https://placehold.co/800x600?text=Visualization+Error"

def text_to_audio(text, topic, output_dir='generated_audio'):
    """
    Converts text to MP3 using gTTS.
    """
    try:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_topic = "".join(c if c.isalnum() else "_" for c in topic)[:20]
        filename = f"{safe_topic}_{timestamp}.mp3"
        filepath = os.path.join(output_dir, filename)
        
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(filepath)
        return filename
    except Exception as e:
        print(f"Audio Error: {e}")
        return None

def detect_dependencies(code):
    """
    Simple parser to find imported libraries.
    """
    deps = set()
    lines = code.split('\n')
    for line in lines:
        line = line.strip()
        if line.startswith('import '):
            parts = line.split()
            if len(parts) > 1:
                deps.add(parts[1].split('.')[0])
        elif line.startswith('from '):
            parts = line.split()
            if len(parts) > 1:
                deps.add(parts[1].split('.')[0])
    
    mapping = {
        'sklearn': 'scikit-learn',
        'cv2': 'opencv-python',
        'PIL': 'Pillow',
        'bs4': 'beautifulsoup4',
        'tensorflow': 'tensorflow',
        'torch': 'torch',
        'pandas': 'pandas',
        'numpy': 'numpy'
    }
    
    final_deps = []
    for d in deps:
        if d in mapping:
            final_deps.append(mapping[d])
        elif d:
            final_deps.append(d)
    
    return list(set(final_deps))