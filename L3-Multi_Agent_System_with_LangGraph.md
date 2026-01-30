# L3: Multi-Agent System with LangGraph - Complete Implementation Guide

A comprehensive guide to building a sophisticated multi-agent system using LangGraph, where agents collaborate through a state machine with complex workflows and decision-making.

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
A sophisticated multi-agent system using LangGraph that implements a state machine for agent coordination, allowing complex workflows, conditional routing, and agent collaboration.

### Example Workflows
- Research → Analysis → Writing → Review pipeline
- Multi-step problem solving with agent handoffs
- Conditional workflows based on intermediate results
- Parallel agent execution with result merging

### How It Works
1. Define workflow as a graph of nodes (agents)
2. Define edges (transitions) between nodes
3. State flows through the graph
4. Agents process state and update it
5. Conditional routing based on state
6. Final state contains complete result

### Key Features
- **Graph-Based Workflow** - Visual workflow definition
- **State Management** - Centralized state handling
- **Conditional Routing** - Dynamic path selection
- **Agent Collaboration** - Agents pass state between each other
- **Error Handling** - Robust error recovery

---

## Prerequisites

### Required Knowledge
- Advanced Python programming
- Understanding of state machines
- Knowledge of graph theory basics
- Familiarity with LangChain/LangGraph

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account

---

## Project Structure

```
langgraph-multi-agent/
│
├── agents/               # Agent definitions
│   ├── researcher.py
│   ├── analyst.py
│   └── writer.py
│
├── workflows/            # Workflow definitions
│   └── research_workflow.py
│
├── .env                  # API keys
│
├── requirements.txt      # Dependencies
│
├── config.py            # Configuration
│
├── state.py             # State definitions
│
├── main.py              # Main application
│
└── README.md           # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir langgraph-multi-agent
cd langgraph-multi-agent
python3 -m venv venv
source venv/bin/activate
mkdir agents workflows
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
langchain==0.1.0
langgraph==0.0.20
openai==1.10.0
python-dotenv==1.0.0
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
MODEL_NAME = "gpt-4"
TEMPERATURE = 0.7
```

### Step 5: Create State Definition

Create `state.py`:
```python
from typing import TypedDict, List, Annotated
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """State that flows through the graph."""
    task: str
    research_result: str
    analysis_result: str
    writing_result: str
    final_result: str
    step: str
    errors: List[str]
```

### Step 6: Create Agents

Create `agents/researcher.py`:
```python
from langchain.llms import OpenAI
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE

def research_agent(state):
    """Research agent node."""
    llm = OpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME
    )
    
    prompt = f"""Research the following task and provide comprehensive information:

Task: {state['task']}

Provide detailed research findings."""
    
    result = llm(prompt)
    
    return {
        "research_result": result,
        "step": "research_complete"
    }

Create `agents/analyst.py`:
```python
from langchain.llms import OpenAI
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE

def analyst_agent(state):
    """Analyst agent node."""
    llm = OpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME
    )
    
    prompt = f"""Analyze the following research and provide insights:

Task: {state['task']}
Research: {state['research_result']}

Provide analytical insights and recommendations."""
    
    result = llm(prompt)
    
    return {
        "analysis_result": result,
        "step": "analysis_complete"
    }

Create `agents/writer.py`:
```python
from langchain.llms import OpenAI
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE

def writer_agent(state):
    """Writer agent node."""
    llm = OpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME
    )
    
    prompt = f"""Write a comprehensive report based on the following:

Task: {state['task']}
Research: {state['research_result']}
Analysis: {state['analysis_result']}

Create a well-structured written report."""
    
    result = llm(prompt)
    
    return {
        "writing_result": result,
        "final_result": result,
        "step": "complete"
    }
```

### Step 7: Create Workflow

Create `workflows/research_workflow.py`:
```python
from langgraph.graph import StateGraph, END
from agents.researcher import research_agent
from agents.analyst import analyst_agent
from agents.writer import writer_agent
from state import AgentState

def should_continue(state):
    """Conditional routing function."""
    if state.get("step") == "research_complete":
        return "analyze"
    elif state.get("step") == "analysis_complete":
        return "write"
    else:
        return END

def create_research_workflow():
    """Create the research workflow graph."""
    workflow = StateGraph(AgentState)
    
    # Add nodes
    workflow.add_node("research", research_agent)
    workflow.add_node("analyze", analyst_agent)
    workflow.add_node("write", writer_agent)
    
    # Set entry point
    workflow.set_entry_point("research")
    
    # Add conditional edges
    workflow.add_conditional_edges(
        "research",
        should_continue,
        {
            "analyze": "analyze",
            END: END
        }
    )
    
    workflow.add_conditional_edges(
        "analyze",
        should_continue,
        {
            "write": "write",
            END: END
        }
    )
    
    workflow.add_edge("write", END)
    
    # Compile graph
    app = workflow.compile()
    
    return app
```

### Step 8: Create Main Application

Create `main.py`:
```python
from workflows.research_workflow import create_research_workflow
from state import AgentState

def main():
    """Main function."""
    print("=" * 60)
    print("🕸️  Multi-Agent System with LangGraph")
    print("=" * 60)
    
    # Create workflow
    print("\nBuilding workflow graph...")
    workflow = create_research_workflow()
    print("✓ Workflow ready")
    
    # Interactive execution
    print("\n" + "=" * 60)
    print("Enter a task for the multi-agent workflow")
    print("Type 'quit' to exit")
    print("=" * 60)
    
    while True:
        task = input("\n📝 Task: ").strip()
        
        if task.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if not task:
            continue
        
        # Initial state
        initial_state = {
            "task": task,
            "research_result": "",
            "analysis_result": "",
            "writing_result": "",
            "final_result": "",
            "step": "start",
            "errors": []
        }
        
        # Execute workflow
        print("\n🔄 Executing workflow...")
        result = workflow.invoke(initial_state)
        
        # Display results
        print("\n" + "=" * 60)
        print("📊 Final Result")
        print("=" * 60)
        print(result.get("final_result", "No result"))
        print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Workflow
1. Run: `python main.py`
2. Enter a task
3. Observe workflow execution
4. Verify final result

### Test 2: Workflow Visualization
- Use LangGraph's visualization features
- Verify graph structure
- Check state transitions

---

## Troubleshooting

### Problem: Graph compilation errors
**Solution:** Ensure all nodes return proper state updates and edges are correctly defined.

### Problem: State not updating
**Solution:** Check that agents return state dictionaries with correct keys.

---

## Next Steps & Enhancements

1. **Visualization** - Graph visualization tools
2. **Parallel Execution** - Run agents in parallel
3. **Error Recovery** - Better error handling
4. **State Persistence** - Save/load workflow state
5. **Dynamic Graphs** - Modify graph at runtime

---

## Summary

You've built a LangGraph multi-agent system that:
✅ **Defines Workflows** - Graph-based workflow definition  
✅ **Manages State** - Centralized state handling  
✅ **Routes Conditionally** - Dynamic path selection  
✅ **Coordinates Agents** - Agents work in sequence  

**Congratulations!** 🎉 You now have a sophisticated multi-agent system.

---

## Additional Resources

- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)
- [State Machines](https://en.wikipedia.org/wiki/Finite-state_machine)

Happy building! 🚀
