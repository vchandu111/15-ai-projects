# L2: Real-Time Assistant - Complete Implementation Guide

A comprehensive guide to building a real-time AI assistant that provides instant responses, maintains conversation context, and supports streaming responses.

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
A real-time AI assistant that provides instant responses, streams text as it generates, maintains conversation history, and supports multiple conversation modes.

### Example Use Cases
- Real-time chat assistant
- Customer support bot
- Interactive Q&A system
- Conversational AI interface

### How It Works
1. User sends message
2. System processes in real-time
3. Response streams word-by-word
4. Conversation context maintained
5. Multiple conversation threads supported

### Key Features
- **Streaming Responses** - See text generate in real-time
- **Context Management** - Maintains conversation history
- **Low Latency** - Fast response times
- **Multi-Thread Support** - Handle multiple conversations
- **Customizable** - Adjustable personality and behavior

---

## Prerequisites

### Required Knowledge
- Python programming (intermediate)
- Understanding of async programming
- Knowledge of WebSockets (for web version)
- Familiarity with LLMs

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account

---

## Project Structure

```
realtime-assistant/
│
├── conversations/         # Store conversation history
│   └── (saved conversations)
│
├── .env                   # API keys
│
├── requirements.txt      # Dependencies
│
├── config.py             # Configuration
│
├── assistant.py          # Core assistant logic
│
├── stream_handler.py     # Streaming logic
│
├── conversation_manager.py # Conversation management
│
├── main.py               # Main application
│
└── README.md             # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir realtime-assistant
cd realtime-assistant
python3 -m venv venv
source venv/bin/activate
mkdir conversations
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
openai==1.10.0
streamlit==1.31.0
python-dotenv==1.0.0
asyncio==3.4.3
```

Install: `pip install -r requirements.txt`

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
CONVERSATIONS_DIR = "conversations"
MODEL_NAME = "gpt-3.5-turbo"
TEMPERATURE = 0.7
MAX_TOKENS = 500
STREAM = True
```

### Step 5: Create Stream Handler

Create `stream_handler.py`:
```python
from openai import OpenAI
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE, MAX_TOKENS

def stream_response(messages, callback=None):
    """Stream response from OpenAI API."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    stream = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
        stream=True
    )
    
    full_response = ""
    for chunk in stream:
        if chunk.choices[0].delta.content is not None:
            content = chunk.choices[0].delta.content
            full_response += content
            if callback:
                callback(content)
    
    return full_response

def get_response(messages):
    """Get non-streaming response."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=messages,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS
    )
    
    return response.choices[0].message.content
```

### Step 6: Create Conversation Manager

Create `conversation_manager.py`:
```python
import json
import os
from datetime import datetime
from config import CONVERSATIONS_DIR

class ConversationManager:
    """Manage conversation history and context."""
    
    def __init__(self, conversation_id=None):
        self.conversation_id = conversation_id or self._generate_id()
        self.messages = []
        self.system_prompt = "You are a helpful AI assistant."
        
        # Load existing conversation if exists
        self.load_conversation()
    
    def _generate_id(self):
        """Generate unique conversation ID."""
        return datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def add_message(self, role, content):
        """Add message to conversation."""
        self.messages.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
    
    def get_messages_for_api(self):
        """Get messages formatted for API."""
        api_messages = [{"role": "system", "content": self.system_prompt}]
        
        for msg in self.messages:
            api_messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        
        return api_messages
    
    def save_conversation(self):
        """Save conversation to file."""
        os.makedirs(CONVERSATIONS_DIR, exist_ok=True)
        filepath = os.path.join(CONVERSATIONS_DIR, f"{self.conversation_id}.json")
        
        conversation_data = {
            "id": self.conversation_id,
            "system_prompt": self.system_prompt,
            "messages": self.messages,
            "created_at": self.messages[0]["timestamp"] if self.messages else datetime.now().isoformat()
        }
        
        with open(filepath, 'w') as f:
            json.dump(conversation_data, f, indent=2)
    
    def load_conversation(self):
        """Load conversation from file."""
        filepath = os.path.join(CONVERSATIONS_DIR, f"{self.conversation_id}.json")
        
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
                self.messages = data.get("messages", [])
                self.system_prompt = data.get("system_prompt", self.system_prompt)
    
    def clear_conversation(self):
        """Clear current conversation."""
        self.messages = []
    
    def set_system_prompt(self, prompt):
        """Set system prompt."""
        self.system_prompt = prompt
```

### Step 7: Create Assistant

Create `assistant.py`:
```python
from stream_handler import stream_response, get_response
from conversation_manager import ConversationManager

class RealTimeAssistant:
    """Real-time AI assistant."""
    
    def __init__(self, conversation_id=None):
        self.conversation = ConversationManager(conversation_id)
    
    def chat(self, user_message, stream=False, callback=None):
        """Process user message and get response."""
        # Add user message
        self.conversation.add_message("user", user_message)
        
        # Get API messages
        messages = self.conversation.get_messages_for_api()
        
        # Get response
        if stream:
            response = stream_response(messages, callback=callback)
        else:
            response = get_response(messages)
        
        # Add assistant response
        self.conversation.add_message("assistant", response)
        
        # Save conversation
        self.conversation.save_conversation()
        
        return response
    
    def set_personality(self, system_prompt):
        """Set assistant personality."""
        self.conversation.set_system_prompt(system_prompt)
    
    def get_history(self):
        """Get conversation history."""
        return self.conversation.messages
    
    def clear_history(self):
        """Clear conversation history."""
        self.conversation.clear_conversation()
```

### Step 8: Create Main Application

Create `main.py`:
```python
from assistant import RealTimeAssistant
import sys

def print_streaming(content):
    """Print streaming content."""
    print(content, end='', flush=True)

def main():
    """Main function."""
    print("=" * 60)
    print("⚡ Real-Time AI Assistant")
    print("=" * 60)
    
    assistant = RealTimeAssistant()
    
    print("\n" + "=" * 60)
    print("Start chatting (type 'quit' to exit)")
    print("Type 'stream' to toggle streaming mode")
    print("Type 'clear' to clear conversation history")
    print("=" * 60)
    
    streaming_mode = True
    
    while True:
        user_input = input("\n👤 You: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if user_input.lower() == 'stream':
            streaming_mode = not streaming_mode
            print(f"Streaming mode: {'ON' if streaming_mode else 'OFF'}")
            continue
        
        if user_input.lower() == 'clear':
            assistant.clear_history()
            print("✓ Conversation history cleared")
            continue
        
        if not user_input:
            continue
        
        # Get response
        if streaming_mode:
            print("\n🤖 Assistant: ", end='', flush=True)
            assistant.chat(user_input, stream=True, callback=print_streaming)
            print()  # New line after streaming
        else:
            print("\n🤖 Thinking...")
            response = assistant.chat(user_input, stream=False)
            print(f"\n🤖 Assistant: {response}")

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Chat
1. Run: `python main.py`
2. Send a message
3. Verify streaming response appears in real-time

### Test 2: Context Management
1. Ask a follow-up question
2. Verify assistant remembers previous context

---

## Troubleshooting

### Problem: Streaming not working
**Solution:** Ensure `STREAM = True` in config and API supports streaming.

### Problem: Context lost
**Solution:** Check conversation manager is saving/loading correctly.

---

## Next Steps & Enhancements

1. **Web Interface** - Streamlit/Gradio web UI
2. **Voice Input** - Speech-to-text integration
3. **Multi-User** - Support multiple users
4. **Plugins** - Add functionality plugins
5. **Memory Management** - Smart context window management

---

## Summary

You've built a real-time assistant that:
✅ **Streams Responses** - Real-time text generation  
✅ **Manages Context** - Maintains conversation history  
✅ **Saves Conversations** - Persists chat history  
✅ **Customizable** - Adjustable personality  

**Congratulations!** 🎉 You now have a real-time AI assistant.

---

## Additional Resources

- [OpenAI Streaming](https://platform.openai.com/docs/api-reference/streaming)
- [Streamlit Chat](https://docs.streamlit.io/knowledge-base/tutorials/build-conversational-apps)

Happy chatting! 🚀
