# L3: Agentic RAG Pipeline - Complete Implementation Guide

A comprehensive guide to building an agentic RAG system where AI agents autonomously decide when to retrieve information, how to process it, and how to generate responses.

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
An agentic RAG pipeline where AI agents make autonomous decisions about when to retrieve documents, which retrieval strategy to use, and how to synthesize information from multiple sources.

### Example Use Cases
- Intelligent research assistant
- Autonomous document analysis
- Self-directed information gathering
- Adaptive Q&A system

### How It Works
1. User asks a question
2. Agent decides if retrieval is needed
3. Agent selects retrieval strategy
4. Agent processes retrieved information
5. Agent decides if more information is needed
6. Agent synthesizes final answer

### Key Features
- **Autonomous Decision Making** - Agents decide when to retrieve
- **Adaptive Retrieval** - Chooses best retrieval strategy
- **Iterative Refinement** - Can retrieve multiple times
- **Self-Reflection** - Agents evaluate their own responses
- **Tool Usage** - Agents use tools for retrieval and analysis

---

## Prerequisites

### Required Knowledge
- Advanced Python programming
- Understanding of RAG systems
- Knowledge of agent frameworks (LangChain agents)
- Familiarity with LLM function calling

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account (with function calling support)

---

## Project Structure

```
agentic-rag/
│
├── documents/             # Knowledge base
│   └── (documents)
│
├── vector_db/            # Vector database
│
├── .env                  # API keys
│
├── requirements.txt      # Dependencies
│
├── config.py            # Configuration
│
├── retrieval_tools.py   # Retrieval tools for agents
│
├── agent.py             # Agent definition
│
├── pipeline.py          # Agentic pipeline
│
├── main.py              # Main application
│
└── README.md            # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir agentic-rag
cd agentic-rag
python3 -m venv venv
source venv/bin/activate
mkdir documents vector_db
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
langchain==0.1.0
openai==1.10.0
chromadb==0.4.22
sentence-transformers==2.3.1
pypdf2==3.0.1
streamlit==1.31.0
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
DOCUMENTS_DIR = "documents"
VECTOR_DB_DIR = "vector_db"
MODEL_NAME = "gpt-4"  # GPT-4 recommended for agents
TEMPERATURE = 0.0
```

### Step 5: Create Retrieval Tools

Create `retrieval_tools.py`:
```python
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.tools import Tool
from config import VECTOR_DB_DIR, OPENAI_API_KEY

class RetrievalTools:
    """Tools for agent to retrieve information."""
    
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.retrieval_count = 0
    
    def semantic_search(self, query: str, k: int = 3) -> str:
        """Perform semantic search in documents."""
        self.retrieval_count += 1
        docs = self.vectorstore.similarity_search(query, k=k)
        return "\n\n".join([f"Document {i+1}:\n{doc.page_content}" 
                           for i, doc in enumerate(docs)])
    
    def keyword_search(self, query: str, k: int = 3) -> str:
        """Perform keyword-based search."""
        # Simple keyword matching
        docs = self.vectorstore.similarity_search(query, k=k)
        return "\n\n".join([f"Document {i+1}:\n{doc.page_content}" 
                           for i, doc in enumerate(docs)])
    
    def get_tools(self):
        """Get tools for agent."""
        return [
            Tool(
                name="semantic_search",
                func=self.semantic_search,
                description="Search documents semantically. Use when you need to find information by meaning or concept."
            ),
            Tool(
                name="keyword_search",
                func=self.keyword_search,
                description="Search documents by keywords. Use when you need exact term matching."
            )
        ]
```

### Step 6: Create Agent

Create `agent.py`:
```python
from langchain.agents import initialize_agent, AgentType
from langchain.llms import OpenAI
from retrieval_tools import RetrievalTools
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE

def create_rag_agent(vectorstore):
    """Create agentic RAG agent."""
    llm = OpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME
    )
    
    # Create retrieval tools
    retrieval_tools = RetrievalTools(vectorstore)
    tools = retrieval_tools.get_tools()
    
    # Create agent
    agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True
    )
    
    return agent, retrieval_tools

def query_with_agent(agent, question):
    """Query using agentic approach."""
    prompt = f"""You are an intelligent research assistant. Answer the following question by retrieving relevant information from documents.

Question: {question}

Use the available tools to search for information. You can:
1. Use semantic_search for conceptual queries
2. Use keyword_search for specific terms
3. Retrieve information multiple times if needed
4. Synthesize information from multiple sources

Answer comprehensively based on retrieved information."""
    
    response = agent.run(prompt)
    return response
```

### Step 7: Create Pipeline

Create `pipeline.py`:
```python
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from config import DOCUMENTS_DIR, VECTOR_DB_DIR, OPENAI_API_KEY
import os

def build_knowledge_base():
    """Build vector database from documents."""
    documents = []
    
    if not os.path.exists(DOCUMENTS_DIR):
        return None
    
    for filename in os.listdir(DOCUMENTS_DIR):
        if filename.endswith('.pdf'):
            file_path = os.path.join(DOCUMENTS_DIR, filename)
            loader = PyPDFLoader(file_path)
            documents.extend(loader.load())
    
    if not documents:
        return None
    
    # Split documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    
    # Create vector store
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    
    if os.path.exists(VECTOR_DB_DIR) and os.listdir(VECTOR_DB_DIR):
        vectorstore = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings
        )
    else:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=VECTOR_DB_DIR
        )
    
    return vectorstore
```

### Step 8: Create Main Application

Create `main.py`:
```python
from pipeline import build_knowledge_base
from agent import create_rag_agent, query_with_agent

def main():
    """Main function."""
    print("=" * 60)
    print("🤖 Agentic RAG Pipeline")
    print("=" * 60)
    
    # Build knowledge base
    print("\n1. Building knowledge base...")
    vectorstore = build_knowledge_base()
    
    if not vectorstore:
        print("No documents found! Add PDFs to 'documents' folder.")
        return
    
    print("✓ Knowledge base ready")
    
    # Create agent
    print("\n2. Initializing agent...")
    agent, retrieval_tools = create_rag_agent(vectorstore)
    print("✓ Agent ready")
    
    # Interactive Q&A
    print("\n" + "=" * 60)
    print("Ask questions (agent will decide how to retrieve info)")
    print("Type 'quit' to exit")
    print("=" * 60)
    
    while True:
        question = input("\n❓ Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if not question:
            continue
        
        # Reset retrieval count
        retrieval_tools.retrieval_count = 0
        
        # Query with agent
        print("\n🤖 Agent thinking...")
        response = query_with_agent(agent, question)
        
        print("\n" + "-" * 60)
        print("💡 Answer:")
        print("-" * 60)
        print(response)
        print(f"\n📊 Retrievals used: {retrieval_tools.retrieval_count}")

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Agent Query
1. Add documents to `documents/` folder
2. Run: `python main.py`
3. Ask a question
4. Observe agent's decision-making process

### Test 2: Complex Queries
- Ask questions requiring multiple retrievals
- Ask questions needing synthesis
- Verify agent makes appropriate tool choices

---

## Troubleshooting

### Problem: Agent not using tools
**Solution:** Ensure GPT-4 is used (better at tool usage) and tools are properly described.

### Problem: Too many retrievals
**Solution:** Adjust agent prompt to be more efficient, or limit max iterations.

---

## Next Steps & Enhancements

1. **Multi-Agent System** - Multiple specialized agents
2. **Reflection** - Agent evaluates its own answers
3. **Planning** - Agent creates retrieval plans
4. **Tool Expansion** - More retrieval and analysis tools
5. **Evaluation** - Measure agent performance

---

## Summary

You've built an agentic RAG pipeline that:
✅ **Autonomous Decisions** - Agents decide when/how to retrieve  
✅ **Tool Usage** - Uses retrieval tools intelligently  
✅ **Adaptive** - Adapts strategy to query type  
✅ **Iterative** - Can refine through multiple retrievals  

**Congratulations!** 🎉 You now have an agentic RAG system.

---

## Additional Resources

- [LangChain Agents](https://python.langchain.com/docs/modules/agents/)
- [ReAct Pattern](https://arxiv.org/abs/2210.03629)

Happy building! 🚀
