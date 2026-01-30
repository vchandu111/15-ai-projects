# L4: Real-Time Voice AI Assistant - Complete Implementation Guide

A comprehensive guide to building a real-time voice AI assistant that can listen, understand speech, process requests, and respond with synthesized voice in real-time.

## 📋 Table of Contents
1. [Overview](#overview)
2. [Prerequisites](#prerequisites)
3. [Project Structure](#project-structure)
4. [Step-by-Step Implementation](#step-by-step-implementation)
5. [Testing Your Application](#testing-your-application)
6. [Troubleshooting](#troubleshooting)
7. [Next Steps & Enhancements](#next-steps--enhancements)

---

## Overview

### What We're Building
A real-time voice AI assistant that processes speech input, understands natural language, generates responses, and speaks them back using text-to-speech, all in real-time.

### Example Interactions
- "What's the weather today?"
- "Set a reminder for 3 PM"
- "Tell me a joke"
- "What can you help me with?"

### How It Works
1. Capture audio from microphone
2. Convert speech to text (STT)
3. Process text with LLM
4. Generate response
5. Convert response to speech (TTS)
6. Play audio output

### Key Features
- **Speech-to-Text** - Real-time speech recognition
- **Natural Language Understanding** - LLM processing
- **Text-to-Speech** - Voice synthesis
- **Real-Time Processing** - Low latency
- **Wake Word Detection** - Optional wake word activation

---

## Prerequisites

### Required Knowledge
- Advanced Python programming
- Understanding of audio processing
- Knowledge of speech recognition
- Familiarity with async programming

### Required Software
- Python 3.8 or higher
- pip (Python package installer)
- Microphone access
- Audio output device

### Required Accounts
- OpenAI API account (for LLM and TTS)
- Or use local models

---

## Project Structure

```
voice-assistant/
│
├── audio/                 # Audio files
│   └── (temp audio files)
│
├── .env                   # API keys
│
├── requirements.txt       # Dependencies
│
├── config.py             # Configuration
│
├── speech_recognition.py # STT logic
│
├── text_to_speech.py     # TTS logic
│
├── assistant.py          # Core assistant
│
├── main.py               # Main application
│
└── README.md             # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir voice-assistant
cd voice-assistant
python3 -m venv venv
source venv/bin/activate
mkdir audio
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
openai==1.10.0
speechrecognition==3.10.0
pyaudio==0.2.14
pyttsx3==2.90
python-dotenv==1.0.0
```

Install: `pip install -r requirements.txt`

**Note:** On macOS, you may need: `brew install portaudio`

### Step 3: Set Up API Keys

Create `.env`:
```
OPENAI_API_KEY=your_api_key_here
```

### Step 4: Create Configuration

Create `config.py`:
```python
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
AUDIO_DIR = "audio"
MODEL_NAME = "gpt-3.5-turbo"
TEMPERATURE = 0.7
LANGUAGE = "en-US"
```

### Step 5: Create Speech Recognition

Create `speech_recognition.py`:
```python
import speech_recognition as sr
from config import LANGUAGE

class SpeechRecognizer:
    """Handle speech-to-text conversion."""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        
        # Adjust for ambient noise
        print("Adjusting for ambient noise...")
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)
        print("Ready!")
    
    def listen(self, timeout=5, phrase_time_limit=10):
        """Listen for speech and convert to text."""
        try:
            with self.microphone as source:
                print("Listening...")
                audio = self.recognizer.listen(
                    source, 
                    timeout=timeout,
                    phrase_time_limit=phrase_time_limit
                )
            
            print("Processing speech...")
            text = self.recognizer.recognize_google(audio, language=LANGUAGE)
            return text
        except sr.WaitTimeoutError:
            return None
        except sr.UnknownValueError:
            print("Could not understand audio")
            return None
        except sr.RequestError as e:
            print(f"Error with speech recognition: {e}")
            return None
    
    def listen_continuous(self, callback):
        """Continuously listen and call callback with text."""
        while True:
            text = self.listen()
            if text:
                callback(text)
```

### Step 6: Create Text-to-Speech

Create `text_to_speech.py`:
```python
import pyttsx3
from openai import OpenAI
from config import OPENAI_API_KEY
import os
from config import AUDIO_DIR

class TextToSpeech:
    """Handle text-to-speech conversion."""
    
    def __init__(self, use_openai_tts=True):
        self.use_openai_tts = use_openai_tts
        
        if use_openai_tts:
            self.client = OpenAI(api_key=OPENAI_API_KEY)
        else:
            # Use local TTS
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', 150)
            self.engine.setProperty('volume', 0.9)
    
    def speak(self, text):
        """Convert text to speech and play."""
        if self.use_openai_tts:
            self._speak_openai(text)
        else:
            self._speak_local(text)
    
    def _speak_openai(self, text):
        """Use OpenAI TTS."""
        os.makedirs(AUDIO_DIR, exist_ok=True)
        filepath = os.path.join(AUDIO_DIR, "response.mp3")
        
        response = self.client.audio.speech.create(
            model="tts-1",
            voice="alloy",
            input=text
        )
        
        response.stream_to_file(filepath)
        
        # Play audio (platform dependent)
        import platform
        system = platform.system()
        if system == "Darwin":  # macOS
            os.system(f"afplay {filepath}")
        elif system == "Linux":
            os.system(f"mpg123 {filepath}")
        elif system == "Windows":
            os.system(f"start {filepath}")
    
    def _speak_local(self, text):
        """Use local TTS."""
        self.engine.say(text)
        self.engine.runAndWait()
```

### Step 7: Create Assistant

Create `assistant.py`:
```python
from openai import OpenAI
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE

class VoiceAssistant:
    """Core voice assistant logic."""
    
    def __init__(self):
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.conversation_history = []
    
    def process_query(self, text):
        """Process user query and generate response."""
        # Add user message to history
        self.conversation_history.append({
            "role": "user",
            "content": text
        })
        
        # Get response from LLM
        response = self.client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "You are a helpful voice assistant. Keep responses concise and conversational."},
                *self.conversation_history[-5:]  # Last 5 messages for context
            ],
            temperature=TEMPERATURE,
            max_tokens=150  # Keep responses short for voice
        )
        
        assistant_response = response.choices[0].message.content
        
        # Add assistant response to history
        self.conversation_history.append({
            "role": "assistant",
            "content": assistant_response
        })
        
        return assistant_response
    
    def reset_conversation(self):
        """Reset conversation history."""
        self.conversation_history = []
```

### Step 8: Create Main Application

Create `main.py`:
```python
from speech_recognition import SpeechRecognizer
from text_to_speech import TextToSpeech
from assistant import VoiceAssistant

def main():
    """Main function."""
    print("=" * 60)
    print("🎤 Real-Time Voice AI Assistant")
    print("=" * 60)
    
    # Initialize components
    print("\nInitializing components...")
    recognizer = SpeechRecognizer()
    tts = TextToSpeech(use_openai_tts=True)
    assistant = VoiceAssistant()
    print("✓ All components ready")
    
    print("\n" + "=" * 60)
    print("Say 'quit' or 'exit' to stop")
    print("=" * 60)
    
    while True:
        # Listen for speech
        text = recognizer.listen()
        
        if not text:
            continue
        
        print(f"\n👤 You said: {text}")
        
        # Check for exit command
        if text.lower() in ['quit', 'exit', 'stop']:
            tts.speak("Goodbye!")
            print("Goodbye! 👋")
            break
        
        # Process query
        print("🤖 Thinking...")
        response = assistant.process_query(text)
        print(f"🤖 Response: {response}")
        
        # Speak response
        print("🔊 Speaking...")
        tts.speak(response)

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Voice Interaction
1. Run: `python main.py`
2. Wait for "Listening..." prompt
3. Speak a question
4. Verify response is spoken back

### Test 2: Conversation
- Ask follow-up questions
- Verify context is maintained
- Test various query types

---

## Troubleshooting

### Problem: Microphone not detected
**Solution:** Check microphone permissions, try different microphone index.

### Problem: Speech recognition errors
**Solution:** Ensure good audio quality, reduce background noise, check internet connection (for Google STT).

### Problem: TTS not working
**Solution:** Check API key, ensure audio output device is working.

---

## Next Steps & Enhancements

1. **Wake Word** - "Hey Assistant" activation
2. **Local Models** - Use Whisper for STT locally
3. **Voice Cloning** - Custom voice synthesis
4. **Multi-Language** - Support multiple languages
5. **Skills/Plugins** - Add functionality plugins
6. **Conversation Memory** - Long-term memory

---

## Summary

You've built a real-time voice assistant that:
✅ **Recognizes Speech** - Converts speech to text  
✅ **Processes Queries** - Understands and responds  
✅ **Synthesizes Speech** - Converts text to voice  
✅ **Real-Time** - Low latency interaction  

**Congratulations!** 🎉 You now have a working voice AI assistant.

---

## Additional Resources

- [SpeechRecognition Library](https://github.com/Uberi/speech_recognition)
- [OpenAI TTS](https://platform.openai.com/docs/guides/text-to-speech)
- [PyAudio](https://people.csail.mit.edu/hubert/pyaudio/)

Happy building! 🚀
