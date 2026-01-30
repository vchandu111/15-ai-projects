# L3: Multi-Agent System with Gemini API - Complete Implementation Guide

A comprehensive guide to building a multi-agent system using Google's Gemini API where specialized agents collaborate to solve complex tasks.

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
A multi-agent system using Google's Gemini API where specialized agents (researcher, writer, analyst, coordinator) work together to accomplish complex tasks through collaboration and communication.

### Example Tasks
- "Research and write a report on AI trends"
- "Analyze market data and create recommendations"
- "Plan a project and break it into tasks"
- "Solve a complex problem step by step"

### How It Works
1. Coordinator agent receives task
2. Coordinator breaks task into subtasks
3. Specialized agents handle their parts
4. Agents communicate and share results
5. Coordinator synthesizes final output
6. Result is returned to user

### Key Features
- **Specialized Agents** - Each agent has specific expertise
- **Collaboration** - Agents work together
- **Coordination** - Central coordinator manages workflow
- **Gemini Integration** - Uses Google's Gemini API
- **Task Decomposition** - Breaks complex tasks into parts

---

## Prerequisites

### Required Knowledge
- Advanced Python programming
- Understanding of multi-agent systems
- Knowledge of agent communication patterns
- Familiarity with Gemini API

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- Google Cloud account with Gemini API access

---

## Project Structure

```
multi-agent-gemini/
│
├── agents/               # Agent definitions
│   ├── coordinator.py
│   ├── researcher.py
│   ├── writer.py
│   └── analyst.py
│
├── .env                  # API keys
│
├── requirements.txt      # Dependencies
│
├── config.py            # Configuration
│
├── agent_manager.py     # Agent orchestration
│
├── main.py              # Main application
│
└── README.md            # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir multi-agent-gemini
cd multi-agent-gemini
python3 -m venv venv
source venv/bin/activate
mkdir agents
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
google-generativeai==0.3.0
python-dotenv==1.0.0
streamlit==1.31.0
```

Install: `pip install -r requirements.txt`

### Step 3: Set Up API Keys

Create `.env`:
```
GEMINI_API_KEY=your_gemini_api_key_here
```

### Step 4: Create Configuration

Create `config.py`:
```python
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-pro"
TEMPERATURE = 0.7
```

### Step 5: Create Base Agent Class

Create `agents/base_agent.py`:
```python
import google.generativeai as genai
from config import GEMINI_API_KEY, MODEL_NAME, TEMPERATURE

class BaseAgent:
    """Base class for all agents."""
    
    def __init__(self, name, role, system_prompt):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        genai.configure(api_key=GEMINI_API_KEY)
        self.model = genai.GenerativeModel(MODEL_NAME)
    
    def process(self, task, context=None):
        """Process a task."""
        prompt = f"""{self.system_prompt}

Task: {task}
"""
        if context:
            prompt += f"\nContext from other agents:\n{context}"
        
        response = self.model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=TEMPERATURE
            )
        )
        
        return response.text
```

### Step 6: Create Specialized Agents

Create `agents/researcher.py`:
```python
from agents.base_agent import BaseAgent

class ResearcherAgent(BaseAgent):
    """Agent specialized in research tasks."""
    
    def __init__(self):
        super().__init__(
            name="Researcher",
            role="Research Specialist",
            system_prompt="""You are a research specialist. Your role is to:
- Gather information on given topics
- Analyze sources and data
- Synthesize findings
- Provide comprehensive research summaries

Be thorough, accurate, and cite your sources when possible."""
        )

Create `agents/writer.py`:
```python
from agents.base_agent import BaseAgent

class WriterAgent(BaseAgent):
    """Agent specialized in writing tasks."""
    
    def __init__(self):
        super().__init__(
            name="Writer",
            role="Content Writer",
            system_prompt="""You are a professional content writer. Your role is to:
- Create well-structured written content
- Write in clear, engaging style
- Organize information logically
- Ensure proper formatting

Write professionally and clearly."""
        )

Create `agents/analyst.py`:
```python
from agents.base_agent import BaseAgent

class AnalystAgent(BaseAgent):
    """Agent specialized in analysis tasks."""
    
    def __init__(self):
        super().__init__(
            name="Analyst",
            role="Data Analyst",
            system_prompt="""You are a data analyst. Your role is to:
- Analyze data and information
- Identify patterns and trends
- Provide insights and recommendations
- Create structured analysis reports

Be analytical, data-driven, and provide actionable insights."""
        )
```

### Step 7: Create Coordinator Agent

Create `agents/coordinator.py`:
```python
from agents.base_agent import BaseAgent

class CoordinatorAgent(BaseAgent):
    """Coordinator agent that manages other agents."""
    
    def __init__(self):
        super().__init__(
            name="Coordinator",
            role="Task Coordinator",
            system_prompt="""You are a task coordinator. Your role is to:
- Break down complex tasks into subtasks
- Assign subtasks to appropriate agents
- Synthesize results from multiple agents
- Ensure task completion

Think step by step and coordinate effectively."""
        )
    
    def decompose_task(self, task):
        """Break task into subtasks."""
        prompt = f"""Break down the following task into subtasks and identify which agent should handle each:

Task: {task}

Available agents:
- Researcher: For research and information gathering
- Writer: For writing and content creation
- Analyst: For data analysis and insights

Provide a structured plan with:
1. Subtask description
2. Assigned agent
3. Expected output

Format as a numbered list."""
        
        response = self.model.generate_content(prompt)
        return response.text
```

### Step 8: Create Agent Manager

Create `agent_manager.py`:
```python
from agents.coordinator import CoordinatorAgent
from agents.researcher import ResearcherAgent
from agents.writer import WriterAgent
from agents.analyst import AnalystAgent

class AgentManager:
    """Manages multi-agent system."""
    
    def __init__(self):
        self.coordinator = CoordinatorAgent()
        self.researcher = ResearcherAgent()
        self.writer = WriterAgent()
        self.analyst = AnalystAgent()
        
        self.agents = {
            "Researcher": self.researcher,
            "Writer": self.writer,
            "Analyst": self.analyst
        }
    
    def execute_task(self, task):
        """Execute task using multi-agent system."""
        print(f"\n📋 Task: {task}")
        
        # Step 1: Decompose task
        print("\n1. Decomposing task...")
        plan = self.coordinator.decompose_task(task)
        print(f"Plan:\n{plan}")
        
        # Step 2: Execute subtasks (simplified - in production, parse plan)
        print("\n2. Executing subtasks...")
        results = {}
        
        # For demo, execute with all agents
        print("\n   Researcher working...")
        results['research'] = self.researcher.process(task)
        
        print("   Analyst working...")
        results['analysis'] = self.analyst.process(task, results.get('research'))
        
        print("   Writer working...")
        results['writing'] = self.writer.process(task, 
            f"Research: {results.get('research')}\nAnalysis: {results.get('analysis')}")
        
        # Step 3: Synthesize results
        print("\n3. Synthesizing results...")
        final_result = self.coordinator.process(
            f"Synthesize the following results into a final output:\n\nResearch: {results['research']}\n\nAnalysis: {results['analysis']}\n\nWriting: {results['writing']}",
            context="Coordinate the final output"
        )
        
        return {
            'plan': plan,
            'results': results,
            'final': final_result
        }
```

### Step 9: Create Main Application

Create `main.py`:
```python
from agent_manager import AgentManager

def main():
    """Main function."""
    print("=" * 60)
    print("🤖 Multi-Agent System with Gemini")
    print("=" * 60)
    
    # Initialize agent manager
    print("\nInitializing agents...")
    manager = AgentManager()
    print("✓ All agents ready")
    
    # Interactive task execution
    print("\n" + "=" * 60)
    print("Enter a task for the multi-agent system")
    print("Type 'quit' to exit")
    print("=" * 60)
    
    while True:
        task = input("\n📝 Task: ").strip()
        
        if task.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if not task:
            continue
        
        # Execute task
        result = manager.execute_task(task)
        
        # Display results
        print("\n" + "=" * 60)
        print("📊 Final Result")
        print("=" * 60)
        print(result['final'])
        print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Task
1. Run: `python main.py`
2. Enter a task: "Research and write about AI trends"
3. Observe agents working
4. Verify final result

### Test 2: Complex Tasks
- Try tasks requiring multiple agents
- Verify coordination works
- Check result quality

---

## Troubleshooting

### Problem: Gemini API errors
**Solution:** Check API key, ensure you have access, check rate limits.

### Problem: Agents not coordinating
**Solution:** Improve coordinator prompts and task decomposition logic.

---

## Next Steps & Enhancements

1. **Better Task Parsing** - Parse coordinator plans automatically
2. **Agent Communication** - Direct agent-to-agent messaging
3. **Task Queue** - Manage multiple tasks
4. **Agent Specialization** - More specialized agents
5. **Evaluation** - Measure agent performance

---

## Summary

You've built a multi-agent system that:
✅ **Coordinates Tasks** - Breaks down complex tasks  
✅ **Specializes Agents** - Each agent has expertise  
✅ **Collaborates** - Agents work together  
✅ **Synthesizes Results** - Combines agent outputs  

**Congratulations!** 🎉 You now have a working multi-agent system.

---

## Additional Resources

- [Gemini API Documentation](https://ai.google.dev/docs)
- [Multi-Agent Systems](https://www.python.org/)

Happy building! 🚀
