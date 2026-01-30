# L2: Multi-Document RAG System - Complete Implementation Guide

A comprehensive guide to building a RAG system that handles multiple documents, maintains document context, and provides source attribution.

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
An advanced RAG system that can handle multiple documents simultaneously, maintain document-specific context, provide accurate source attribution, and support document filtering.

### Example Use Cases
- Research across multiple papers
- Multi-document Q&A system
- Knowledge base with multiple sources
- Document comparison and analysis

### How It Works
1. Load multiple documents from different sources
2. Process and chunk each document separately
3. Store with document-specific metadata
4. Retrieve relevant chunks across all documents
5. Generate answers with proper source citations
6. Support filtering by document type/source

### Key Features
- **Multi-Document Support** - Handle many documents simultaneously
- **Source Attribution** - Track which document each answer comes from
- **Document Filtering** - Query specific documents or types
- **Metadata Management** - Rich metadata for organization
- **Cross-Document Synthesis** - Combine information from multiple sources

---

## Prerequisites

### Required Knowledge
- Python programming (intermediate)
- Understanding of RAG concepts
- Knowledge of vector databases
- Familiarity with metadata

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account

---

## Project Structure

```
multi-doc-rag/
│
├── documents/             # Store documents here
│   ├── category1/
│   │   ├── doc1.pdf
│   │   └── doc2.pdf
│   └── category2/
│       └── doc3.txt
│
├── vector_db/             # Vector database
│
├── .env                   # API keys
│
├── requirements.txt       # Dependencies
│
├── config.py             # Configuration
│
├── document_manager.py   # Document organization
│
├── metadata_handler.py   # Metadata management
│
├── multi_rag.py         # Multi-document RAG logic
│
├── main.py              # Main application
│
└── README.md            # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir multi-doc-rag
cd multi-doc-rag
python3 -m venv venv
source venv/bin/activate
mkdir -p documents/{category1,category2} vector_db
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
pandas==2.1.0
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

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5

MODEL_NAME = "gpt-3.5-turbo"
TEMPERATURE = 0.0
```

### Step 5: Create Document Manager

Create `document_manager.py`:
```python
import os
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import DOCUMENTS_DIR, CHUNK_SIZE, CHUNK_OVERLAP

def load_document_with_metadata(file_path, category=None):
    """Load document and add metadata."""
    # Determine file type and load
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith('.txt'):
        loader = TextLoader(file_path, encoding='utf-8')
    else:
        raise ValueError(f"Unsupported file type: {file_path}")
    
    documents = loader.load()
    
    # Add metadata
    filename = os.path.basename(file_path)
    for doc in documents:
        doc.metadata['source_file'] = filename
        doc.metadata['source_path'] = file_path
        doc.metadata['category'] = category or 'uncategorized'
        doc.metadata['file_type'] = os.path.splitext(filename)[1][1:]
    
    return documents

def load_all_documents_by_category(base_dir):
    """Load all documents organized by category."""
    all_documents = []
    categories = {}
    
    if not os.path.exists(base_dir):
        return all_documents, categories
    
    # Iterate through categories
    for category in os.listdir(base_dir):
        category_path = os.path.join(base_dir, category)
        
        if not os.path.isdir(category_path):
            continue
        
        categories[category] = []
        
        # Load documents in category
        for filename in os.listdir(category_path):
            file_path = os.path.join(category_path, filename)
            
            if os.path.isfile(file_path):
                try:
                    docs = load_document_with_metadata(file_path, category)
                    all_documents.extend(docs)
                    categories[category].append({
                        'filename': filename,
                        'path': file_path,
                        'pages': len(docs)
                    })
                except Exception as e:
                    print(f"Error loading {filename}: {e}")
    
    return all_documents, categories

def split_documents_with_metadata(documents):
    """Split documents while preserving metadata."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len
    )
    
    chunks = text_splitter.split_documents(documents)
    
    # Ensure metadata is preserved
    for chunk in chunks:
        if 'source_file' not in chunk.metadata:
            chunk.metadata['source_file'] = 'unknown'
        if 'category' not in chunk.metadata:
            chunk.metadata['category'] = 'uncategorized'
    
    return chunks
```

### Step 6: Create Metadata Handler

Create `metadata_handler.py`:
```python
def get_document_summary(vectorstore):
    """Get summary of documents in vector store."""
    # This would require querying the vector store
    # For now, return basic info
    return {
        'total_documents': 'N/A',
        'categories': 'N/A'
    }

def filter_by_category(vectorstore, category):
    """Filter retriever by category."""
    from langchain.vectorstores import Chroma
    
    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 5,
            "filter": {"category": category}
        }
    )
    return retriever

def get_source_attribution(sources):
    """Extract source information from retrieved documents."""
    attribution = {}
    
    for source in sources:
        filename = source.metadata.get('source_file', 'Unknown')
        category = source.metadata.get('category', 'Unknown')
        
        if filename not in attribution:
            attribution[filename] = {
                'category': category,
                'chunks': 0,
                'pages': set()
            }
        
        attribution[filename]['chunks'] += 1
        if 'page' in source.metadata:
            attribution[filename]['pages'].add(source.metadata['page'])
    
    # Convert pages sets to sorted lists
    for filename in attribution:
        attribution[filename]['pages'] = sorted(attribution[filename]['pages'])
    
    return attribution
```

### Step 7: Create Multi-Document RAG

Create `multi_rag.py`:
```python
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from config import VECTOR_DB_DIR, OPENAI_API_KEY, MODEL_NAME, TEMPERATURE, TOP_K
from metadata_handler import get_source_attribution

def create_multi_doc_vectorstore(chunks):
    """Create vector store with multi-document support."""
    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_DIR
    )
    
    return vectorstore

def load_multi_doc_vectorstore():
    """Load existing vector store."""
    import os
    
    if os.path.exists(VECTOR_DB_DIR) and os.listdir(VECTOR_DB_DIR):
        embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
        vectorstore = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        return vectorstore
    return None

def create_multi_doc_qa_chain(vectorstore, filter_category=None):
    """Create Q&A chain with optional category filtering."""
    llm = OpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME
    )
    
    # Custom prompt for multi-document answers
    template = """You are answering questions based on information from multiple documents.
When providing your answer, cite which document(s) the information comes from.

Context from documents:
{context}

Question: {question}

Answer (include source citations):"""
    
    PROMPT = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )
    
    # Configure retriever
    search_kwargs = {"k": TOP_K}
    if filter_category:
        search_kwargs["filter"] = {"category": filter_category}
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs=search_kwargs),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    return qa_chain

def query_multi_doc(qa_chain, question):
    """Query across multiple documents."""
    result = qa_chain({"query": question})
    
    answer = result["result"]
    sources = result.get("source_documents", [])
    attribution = get_source_attribution(sources)
    
    return {
        "answer": answer,
        "sources": sources,
        "attribution": attribution
    }
```

### Step 8: Create Main Application

Create `main.py`:
```python
from document_manager import load_all_documents_by_category, split_documents_with_metadata
from multi_rag import create_multi_doc_vectorstore, load_multi_doc_vectorstore, create_multi_doc_qa_chain, query_multi_doc
from config import DOCUMENTS_DIR

def build_multi_doc_rag():
    """Build multi-document RAG system."""
    print("=" * 60)
    print("📚 Multi-Document RAG System")
    print("=" * 60)
    
    # Load documents
    print("\n1. Loading documents...")
    documents, categories = load_all_documents_by_category(DOCUMENTS_DIR)
    
    if not documents:
        print("No documents found! Add documents to 'documents' folder.")
        return None, None
    
    print(f"\nLoaded documents from {len(categories)} categories:")
    for category, docs in categories.items():
        print(f"  {category}: {len(docs)} document(s)")
    
    # Try to load existing vector store
    vectorstore = load_multi_doc_vectorstore()
    
    if vectorstore is None:
        print("\n2. Splitting documents...")
        chunks = split_documents_with_metadata(documents)
        
        print("\n3. Creating vector store...")
        vectorstore = create_multi_doc_vectorstore(chunks)
    else:
        print("\n✓ Using existing vector store")
    
    return vectorstore, categories

def main():
    """Main function."""
    vectorstore, categories = build_multi_doc_rag()
    
    if not vectorstore:
        return
    
    print("\n" + "=" * 60)
    print("Ask questions across all documents")
    print("Type 'filter:<category>' to filter by category")
    print("Type 'quit' to exit")
    print("=" * 60)
    
    current_filter = None
    
    while True:
        user_input = input("\n❓ Your question: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if user_input.startswith('filter:'):
            category = user_input.split(':', 1)[1].strip()
            if category in categories:
                current_filter = category
                print(f"✓ Filtering by category: {category}")
            else:
                print(f"Category '{category}' not found. Available: {list(categories.keys())}")
            continue
        
        if not user_input:
            continue
        
        # Create Q&A chain with filter
        qa_chain = create_multi_doc_qa_chain(vectorstore, filter_category=current_filter)
        
        print("\n🔍 Searching documents...")
        result = query_multi_doc(qa_chain, user_input)
        
        # Display answer
        print("\n" + "-" * 60)
        print("💡 Answer:")
        print("-" * 60)
        print(result["answer"])
        
        # Display source attribution
        if result["attribution"]:
            print("\n" + "-" * 60)
            print("📚 Sources:")
            print("-" * 60)
            for filename, info in result["attribution"].items():
                print(f"\n📄 {filename}")
                print(f"   Category: {info['category']}")
                print(f"   Chunks used: {info['chunks']}")
                if info['pages']:
                    print(f"   Pages: {', '.join(map(str, info['pages']))}")

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Multi-Document Query
1. Add documents to different category folders
2. Run: `python main.py`
3. Ask a question that spans multiple documents
4. Verify answer cites multiple sources

### Test 2: Category Filtering
1. Use `filter:category1` command
2. Ask a question
3. Verify only documents from that category are used

---

## Troubleshooting

### Problem: Sources not showing correctly
**Solution:** Ensure metadata is preserved during chunking. Check `split_documents_with_metadata` function.

### Problem: Filtering not working
**Solution:** Verify category names match exactly and metadata is set correctly.

---

## Next Steps & Enhancements

1. **Document Versioning** - Track document versions
2. **Update Detection** - Detect when documents change
3. **Document Comparison** - Compare information across documents
4. **Advanced Filtering** - Filter by date, author, etc.
5. **Document Summarization** - Auto-summarize each document
6. **Web Interface** - Multi-document browser UI

---

## Summary

You've built a multi-document RAG system that:
✅ **Handles Multiple Documents** - Processes many documents simultaneously  
✅ **Maintains Context** - Tracks document sources and metadata  
✅ **Provides Attribution** - Cites specific documents in answers  
✅ **Supports Filtering** - Query specific document categories  

**Congratulations!** 🎉 You now have a production-ready multi-document RAG system.

---

## Additional Resources

- [LangChain Multi-Document RAG](https://python.langchain.com/docs/use_cases/question_answering/)
- [ChromaDB Filtering](https://docs.trychroma.com/usage-guide#using-where-filters)

Happy building! 🚀
