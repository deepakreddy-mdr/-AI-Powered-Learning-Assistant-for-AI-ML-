import os
import logging
import secrets
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# Import our consolidated utils
from utils import generate_content_gemini, text_to_audio, generate_image_gemini, detect_dependencies

# Setup Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load Environment Variables from .env file
load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', secrets.token_hex(16))

# Configuration
UPLOAD_FOLDER = 'uploads'
AUDIO_FOLDER = 'generated_audio'
CODE_FOLDER = 'generated_code'

# Ensure directories exist
for folder in [UPLOAD_FOLDER, AUDIO_FOLDER, CODE_FOLDER]:
    os.makedirs(folder, exist_ok=True)

# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/generate-text', methods=['POST'])
def api_generate_text():
    try:
        data = request.get_json()
        topic = data.get('topic')
        depth = data.get('length', 'Detailed')
        
        # Dual Method: Check Frontend data first, then Backend .env
        api_key = data.get('api_key')
        if not api_key or api_key.strip() == "":
            api_key = os.getenv('GEMINI_API_KEY')

        if not topic:
            return jsonify({'error': 'Topic is required.'}), 400
        if not api_key:
            return jsonify({'error': 'API Key is missing. Please configure it in Settings or add GEMINI_API_KEY to .env file.'}), 400

        prompt = f"""
        Act as an expert ML Tutor. Explain the topic: '{topic}'.
        Depth: {depth}.
        Format: Use Markdown. Include a clear Learning Objective, Key Concepts, Real-world Examples, and a Summary.
        """
        
        content = generate_content_gemini(api_key, prompt)
        if not content:
            return jsonify({'error': 'AI Generation failed. Check your API Key.'}), 500
            
        return jsonify({'success': True, 'content': content})
    except Exception as e:
        logger.error(f"Text Gen Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate-code', methods=['POST'])
def api_generate_code():
    try:
        data = request.get_json()
        topic = data.get('topic')
        complexity = data.get('length', 'Intermediate')
        
        # Dual Method: Check Frontend data first, then Backend .env
        api_key = data.get('api_key')
        if not api_key or api_key.strip() == "":
            api_key = os.getenv('GEMINI_API_KEY')

        if not topic:
            return jsonify({'error': 'Topic is required.'}), 400
        if not api_key:
            return jsonify({'error': 'API Key is missing. Please configure it in Settings or add GEMINI_API_KEY to .env file.'}), 400

        prompt = f"""
        Act as an expert Python ML Developer. Write a complete, runnable Python script for: '{topic}'.
        Complexity: {complexity}.
        Requirements: 
        1. Include comments explaining the logic.
        2. Detect and list dependencies in comments.
        3. Do not use Markdown code blocks (```python), just return the raw code.
        """

        code_content = generate_content_gemini(api_key, prompt)
        
        if not code_content:
            return jsonify({'error': 'Code generation failed.'}), 500

        # Simple cleanup if the model wraps it in backticks
        clean_code = code_content.replace("```python", "").replace("```", "").strip()
        
        # Save to file
        filename = f"{secure_filename(topic.replace(' ', '_'))}.py"
        filepath = os.path.join(CODE_FOLDER, filename)
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(clean_code)

        dependencies = detect_dependencies(clean_code)

        return jsonify({
            'success': True, 
            'code': clean_code, 
            'filename': filename,
            'dependencies': dependencies
        })
    except Exception as e:
        logger.error(f"Code Gen Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate-audio', methods=['POST'])
def api_generate_audio():
    try:
        data = request.get_json()
        topic = data.get('topic')
        
        # Dual Method: Check Frontend data first, then Backend .env
        api_key = data.get('api_key')
        if not api_key or api_key.strip() == "":
            api_key = os.getenv('GEMINI_API_KEY')

        if not topic:
            return jsonify({'error': 'Topic is required.'}), 400
        if not api_key:
            return jsonify({'error': 'API Key is missing. Please configure it in Settings or add GEMINI_API_KEY to .env file.'}), 400

        # 1. Generate the script
        script_prompt = f"Write a conversational, engaging audio script explaining '{topic}' for a student listening on the go. Keep it under 2 minutes reading time."
        script = generate_content_gemini(api_key, script_prompt)
        
        if not script:
             return jsonify({'error': 'Failed to generate script.'}), 500

        # 2. Convert to Audio
        filename = text_to_audio(script, topic, output_dir=AUDIO_FOLDER)
        
        if not filename:
            return jsonify({'error': 'Audio conversion failed'}), 500

        return jsonify({'success': True, 'script': script, 'filename': filename})
    except Exception as e:
        logger.error(f"Audio Gen Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate-image', methods=['POST'])
def api_generate_image():
    try:
        data = request.get_json()
        topic = data.get('topic')
        
        # Dual Method: Check Frontend data first, then Backend .env
        api_key = data.get('api_key')
        if not api_key or api_key.strip() == "":
            api_key = os.getenv('GEMINI_API_KEY')

        if not topic:
            return jsonify({'error': 'Topic is required.'}), 400
        if not api_key:
            return jsonify({'error': 'API Key is missing. Please configure it in Settings or add GEMINI_API_KEY to .env file.'}), 400

        # 1. Get a prompt from Gemini Text model
        prompt_enhancer = f"Create a detailed image generation prompt to visualize the machine learning concept: '{topic}'. It should be an educational diagram. Output ONLY the prompt text."
        image_prompt = generate_content_gemini(api_key, prompt_enhancer)
        
        if not image_prompt:
             return jsonify({'error': 'Failed to generate image prompt.'}), 500

        # 2. Generate Image using Imagen 3 via new SDK
        image_b64 = generate_image_gemini(api_key, image_prompt)
        
        if not image_b64:
             return jsonify({'error': 'Image generation failed or not supported by this API key tier.'}), 422

        return jsonify({'success': True, 'image_data': image_b64, 'prompt': image_prompt})

    except Exception as e:
        logger.error(f"Image Gen Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/download/<folder>/<filename>')
def download_file(folder, filename):
    try:
        if folder == 'code':
            directory = CODE_FOLDER
        elif folder == 'audio':
            directory = AUDIO_FOLDER
        else:
            return "Invalid folder", 400
        return send_file(os.path.join(directory, filename), as_attachment=True)
    except Exception as e:
        return str(e), 404

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)