# L3: Automated Research Agent - Complete Implementation Guide

A comprehensive guide to building an autonomous research agent that can search the web, analyze information, synthesize findings, and generate research reports.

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
An autonomous research agent that can conduct research on any topic by searching the web, analyzing sources, synthesizing information, and generating comprehensive research reports.

### Example Research Topics
- "Latest developments in quantum computing"
- "Impact of AI on healthcare in 2024"
- "Climate change mitigation strategies"
- "Recent breakthroughs in renewable energy"

### How It Works
1. User provides research topic
2. Agent searches web for relevant information
3. Agent analyzes and evaluates sources
4. Agent synthesizes findings
5. Agent generates structured research report
6. Agent cites sources properly

### Key Features
- **Web Search** - Autonomous web searching
- **Source Analysis** - Evaluates source credibility
- **Information Synthesis** - Combines multiple sources
- **Report Generation** - Creates structured reports
- **Citation Management** - Proper source attribution

---

## Prerequisites

### Required Knowledge
- Advanced Python programming
- Understanding of web scraping
- Knowledge of agent frameworks
- Familiarity with research methodologies

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account
- SerpAPI or Google Search API (for web search)

---

## Project Structure

```
research-agent/
│
├── research_reports/     # Generated reports
│   └── (reports saved here)
│
├── .env                  # API keys
│
├── requirements.txt      # Dependencies
│
├── config.py            # Configuration
│
├── search_tools.py     # Web search tools
│
├── research_agent.py   # Research agent logic
│
├── report_generator.py # Report generation
│
├── main.py             # Main application
│
└── README.md           # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir research-agent
cd research-agent
python3 -m venv venv
source venv/bin/activate
mkdir research_reports
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
langchain==0.1.0
openai==1.10.0
google-search-results==2.4.2
beautifulsoup4==4.12.0
requests==2.31.0
streamlit==1.31.0
python-dotenv==1.0.0
markdown==3.5.0
```

Install: `pip install -r requirements.txt`

### Step 3: Set Up API Keys

Create `.env`:
```
OPENAI_API_KEY=your_api_key_here
SERPAPI_KEY=your_serpapi_key_here  # Or use alternative
```

### Step 4: Create Configuration

Create `config.py`:
```python
import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPAPI_KEY = os.getenv("SERPAPI_KEY")
REPORTS_DIR = "research_reports"
MODEL_NAME = "gpt-4"
TEMPERATURE = 0.3
MAX_SEARCH_RESULTS = 10
```

### Step 5: Create Search Tools

Create `search_tools.py`:
```python
from serpapi import GoogleSearch
from config import SERPAPI_KEY
import requests
from bs4 import BeautifulSoup

def search_web(query, num_results=10):
    """Search web using SerpAPI."""
    params = {
        "q": query,
        "api_key": SERPAPI_KEY,
        "num": num_results
    }
    
    search = GoogleSearch(params)
    results = search.get_dict()
    
    search_results = []
    if "organic_results" in results:
        for result in results["organic_results"]:
            search_results.append({
                "title": result.get("title", ""),
                "snippet": result.get("snippet", ""),
                "link": result.get("link", ""),
                "source": result.get("source", "")
            })
    
    return search_results

def fetch_webpage_content(url):
    """Fetch and extract text content from webpage."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        response = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        text = soup.get_text()
        # Clean up text
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text[:5000]  # Limit to 5000 chars
    except Exception as e:
        return f"Error fetching content: {str(e)}"
```

### Step 6: Create Research Agent

Create `research_agent.py`:
```python
from langchain.agents import initialize_agent, AgentType
from langchain.llms import OpenAI
from langchain.tools import Tool
from search_tools import search_web, fetch_webpage_content
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE, MAX_SEARCH_RESULTS

def create_research_tools():
    """Create tools for research agent."""
    def search_tool(query: str) -> str:
        """Search the web for information."""
        results = search_web(query, MAX_SEARCH_RESULTS)
        formatted = "\n\n".join([
            f"Title: {r['title']}\nSnippet: {r['snippet']}\nLink: {r['link']}"
            for r in results
        ])
        return formatted
    
    def fetch_content_tool(url: str) -> str:
        """Fetch detailed content from a URL."""
        return fetch_webpage_content(url)
    
    return [
        Tool(
            name="web_search",
            func=search_tool,
            description="Search the web for information. Use this to find sources and information about your research topic."
        ),
        Tool(
            name="fetch_webpage",
            func=fetch_content_tool,
            description="Fetch detailed content from a webpage URL. Use this to get more information from a specific source."
        )
    ]

def create_research_agent():
    """Create research agent."""
    llm = OpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME
    )
    
    tools = create_research_tools()
    
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True
    )
    
    return agent

def conduct_research(agent, topic):
    """Conduct research on a topic."""
    prompt = f"""You are a research assistant. Conduct comprehensive research on the following topic:

Topic: {topic}

Your research process should:
1. Search for recent and relevant information
2. Evaluate source credibility
3. Gather information from multiple sources
4. Synthesize findings
5. Identify key points and insights

Use web_search to find information, and fetch_webpage to get detailed content from promising sources.

After gathering information, provide a comprehensive summary of your findings."""
    
    findings = agent.run(prompt)
    return findings
```

### Step 7: Create Report Generator

Create `report_generator.py`:
```python
from openai import OpenAI
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE, REPORTS_DIR
import os
from datetime import datetime

def generate_research_report(topic, findings):
    """Generate structured research report."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    prompt = f"""Based on the following research findings, create a comprehensive research report.

Research Topic: {topic}

Research Findings:
{findings}

Create a well-structured research report with the following sections:
1. Executive Summary
2. Introduction
3. Key Findings
4. Analysis
5. Conclusions
6. References

Format the report in Markdown."""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a research report writer. Create professional, well-structured research reports."},
            {"role": "user", "content": prompt}
        ],
        temperature=TEMPERATURE,
        max_tokens=2000
    )
    
    report = response.choices[0].message.content
    return report

def save_report(topic, report):
    """Save report to file."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    # Create filename from topic
    filename = "".join(c for c in topic[:50] if c.isalnum() or c in (' ', '-', '_')).strip()
    filename = filename.replace(' ', '_')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = os.path.join(REPORTS_DIR, f"{filename}_{timestamp}.md")
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"# Research Report: {topic}\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        f.write(report)
    
    return filepath
```

### Step 8: Create Main Application

Create `main.py`:
```python
from research_agent import create_research_agent, conduct_research
from report_generator import generate_research_report, save_report

def main():
    """Main function."""
    print("=" * 60)
    print("🔬 Automated Research Agent")
    print("=" * 60)
    
    # Create agent
    print("\n1. Initializing research agent...")
    agent = create_research_agent()
    print("✓ Agent ready")
    
    # Get research topic
    print("\n" + "=" * 60)
    print("Enter a research topic")
    print("Type 'quit' to exit")
    print("=" * 60)
    
    while True:
        topic = input("\n🔬 Research topic: ").strip()
        
        if topic.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if not topic:
            continue
        
        # Conduct research
        print(f"\n🔍 Researching: {topic}")
        print("This may take a few minutes...")
        
        findings = conduct_research(agent, topic)
        
        # Generate report
        print("\n📝 Generating research report...")
        report = generate_research_report(topic, findings)
        
        # Save report
        filepath = save_report(topic, report)
        
        print("\n" + "=" * 60)
        print("📄 Research Report")
        print("=" * 60)
        print(report)
        print(f"\n✓ Report saved to: {filepath}")

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Research
1. Run: `python main.py`
2. Enter a research topic
3. Wait for research to complete
4. Verify report is generated and saved

### Test 2: Different Topics
- Try various research topics
- Verify agent searches appropriately
- Check report quality

---

## Troubleshooting

### Problem: Search API errors
**Solution:** Check API key is valid and you have credits/quota remaining.

### Problem: Report quality issues
**Solution:** Adjust prompt, use GPT-4, or refine research findings.

---

## Next Steps & Enhancements

1. **Multi-Source Verification** - Cross-check information
2. **Citation Extraction** - Better source tracking
3. **Visualizations** - Add charts to reports
4. **Research Templates** - Different report formats
5. **Collaborative Research** - Multiple agents working together

---

## Summary

You've built an automated research agent that:
✅ **Searches Web** - Finds relevant information  
✅ **Analyzes Sources** - Evaluates credibility  
✅ **Synthesizes Findings** - Combines information  
✅ **Generates Reports** - Creates structured reports  
✅ **Manages Citations** - Tracks sources  

**Congratulations!** 🎉 You now have an autonomous research agent.

---

## Additional Resources

- [SerpAPI Documentation](https://serpapi.com/)
- [LangChain Agents](https://python.langchain.com/docs/modules/agents/)

Happy researching! 🚀
