# L2: Build RAG From Scratch - Complete Implementation Guide

A comprehensive guide to building a Retrieval-Augmented Generation (RAG) system from scratch, understanding every component and how they work together.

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
A complete RAG system built from scratch that retrieves relevant information from documents and uses it to generate accurate, context-aware answers.

### Example Use Cases
- Document Q&A system
- Knowledge base assistant
- Research assistant
- Customer support bot

### How It Works
1. Load and process documents
2. Split documents into chunks
3. Create embeddings (vector representations)
4. Store embeddings in vector database
5. Retrieve relevant chunks for queries
6. Generate answers using retrieved context

### Key Features
- **Document Processing** - Handle PDFs, text files, and more
- **Semantic Search** - Find relevant information by meaning
- **Context-Aware Answers** - Generate answers grounded in documents
- **Scalable Architecture** - Handle large document collections

---

## Prerequisites

### Required Knowledge
- Python programming (intermediate)
- Understanding of vectors and embeddings
- Basic knowledge of databases
- Familiarity with LLMs

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account (or use local embeddings)

---

## Project Structure

```
rag-from-scratch/
│
├── documents/              # Store documents here
│   ├── doc1.pdf
│   └── doc2.txt
│
├── vector_db/             # Vector database (auto-created)
│
├── .env                   # API keys
│
├── requirements.txt       # Dependencies
│
├── config.py             # Configuration
│
├── document_loader.py    # Document loading logic
│
├── embeddings.py         # Embedding generation
│
├── vector_store.py       # Vector database operations
│
├── retriever.py         # Retrieval logic
│
├── generator.py         # Answer generation
│
├── main.py              # Main application
│
└── README.md            # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir rag-from-scratch
cd rag-from-scratch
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
numpy==1.24.0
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

# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval configuration
TOP_K = 3  # Number of chunks to retrieve

# Generation configuration
MODEL_NAME = "gpt-3.5-turbo"
TEMPERATURE = 0.0
```

### Step 5: Create Document Loader

Create `document_loader.py`:
```python
import os
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from config import DOCUMENTS_DIR, CHUNK_SIZE, CHUNK_OVERLAP

def load_document(file_path):
    """Load a single document based on file type."""
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
        return loader.load()
    elif file_path.endswith('.txt'):
        loader = TextLoader(file_path, encoding='utf-8')
        return loader.load()
    else:
        raise ValueError(f"Unsupported file type: {file_path}")

def load_all_documents(directory):
    """Load all documents from directory."""
    documents = []
    
    if not os.path.exists(directory):
        print(f"Directory '{directory}' does not exist!")
        return documents
    
    for filename in os.listdir(directory):
        file_path = os.path.join(directory, filename)
        
        if os.path.isfile(file_path):
            try:
                print(f"Loading: {filename}")
                docs = load_document(file_path)
                documents.extend(docs)
                print(f"  ✓ Loaded {len(docs)} pages/chunks")
            except Exception as e:
                print(f"  ✗ Error loading {filename}: {e}")
    
    return documents

def split_documents(documents):
    """Split documents into chunks."""
    print(f"\nSplitting {len(documents)} documents into chunks...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")
    
    return chunks
```

### Step 6: Create Embeddings Module

Create `embeddings.py`:
```python
from langchain.embeddings import OpenAIEmbeddings
from sentence_transformers import SentenceTransformer
from config import OPENAI_API_KEY

class EmbeddingGenerator:
    """Generate embeddings for text chunks."""
    
    def __init__(self, use_openai=True):
        self.use_openai = use_openai
        
        if use_openai:
            if not OPENAI_API_KEY:
                raise ValueError("OPENAI_API_KEY required for OpenAI embeddings")
            self.embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
        else:
            # Use local model
            print("Loading local embedding model...")
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def embed_text(self, text):
        """Generate embedding for a single text."""
        if self.use_openai:
            return self.embeddings.embed_query(text)
        else:
            return self.model.encode(text).tolist()
    
    def embed_documents(self, texts):
        """Generate embeddings for multiple texts."""
        if self.use_openai:
            return self.embeddings.embed_documents(texts)
        else:
            return self.model.encode(texts).tolist()
```

### Step 7: Create Vector Store

Create `vector_store.py`:
```python
import os
from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from config import VECTOR_DB_DIR, OPENAI_API_KEY

def create_vector_store(chunks, embeddings):
    """Create vector store from document chunks."""
    print("\nCreating vector store...")
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DB_DIR
    )
    
    print(f"✓ Vector store created in '{VECTOR_DB_DIR}'")
    return vectorstore

def load_vector_store(embeddings):
    """Load existing vector store."""
    if os.path.exists(VECTOR_DB_DIR) and os.listdir(VECTOR_DB_DIR):
        print("Loading existing vector store...")
        vectorstore = Chroma(
            persist_directory=VECTOR_DB_DIR,
            embedding_function=embeddings
        )
        print("✓ Vector store loaded")
        return vectorstore
    return None
```

### Step 8: Create Retriever

Create `retriever.py`:
```python
from config import TOP_K

def create_retriever(vectorstore, top_k=TOP_K):
    """Create retriever from vector store."""
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": top_k}
    )
    return retriever

def retrieve_documents(retriever, query):
    """Retrieve relevant documents for a query."""
    docs = retriever.get_relevant_documents(query)
    return docs
```

### Step 9: Create Generator

Create `generator.py`:
```python
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE

def create_llm():
    """Create LLM instance."""
    return OpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME
    )

def create_qa_prompt():
    """Create prompt template for Q&A."""
    template = """Use the following pieces of context to answer the question. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}

Answer:"""
    
    return PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )

def generate_answer(llm, prompt_template, context, question):
    """Generate answer using LLM."""
    formatted_prompt = prompt_template.format(
        context=context,
        question=question
    )
    
    response = llm(formatted_prompt)
    return response.strip()
```

### Step 10: Create Main Application

Create `main.py`:
```python
from document_loader import load_all_documents, split_documents
from embeddings import EmbeddingGenerator
from vector_store import create_vector_store, load_vector_store
from retriever import create_retriever, retrieve_documents
from generator import create_llm, create_qa_prompt, generate_answer
from config import DOCUMENTS_DIR, OPENAI_API_KEY

def build_rag_system(use_openai_embeddings=True):
    """Build complete RAG system."""
    print("=" * 60)
    print("🔍 Building RAG System")
    print("=" * 60)
    
    # Initialize embeddings
    print("\n1. Initializing embeddings...")
    embeddings_gen = EmbeddingGenerator(use_openai=use_openai_embeddings)
    embeddings = embeddings_gen.embeddings if use_openai_embeddings else embeddings_gen.model
    
    # Try to load existing vector store
    vectorstore = load_vector_store(embeddings)
    
    if vectorstore is None:
        print("\n2. Loading documents...")
        documents = load_all_documents(DOCUMENTS_DIR)
        
        if not documents:
            print("No documents found! Add files to 'documents' folder.")
            return None, None, None
        
        print("\n3. Splitting documents...")
        chunks = split_documents(documents)
        
        print("\n4. Creating vector store...")
        vectorstore = create_vector_store(chunks, embeddings)
    else:
        print("\n✓ Using existing vector store")
    
    # Create retriever
    print("\n5. Creating retriever...")
    retriever = create_retriever(vectorstore)
    
    # Create LLM and prompt
    print("\n6. Initializing LLM...")
    llm = create_llm()
    prompt_template = create_qa_prompt()
    
    print("\n✓ RAG system ready!")
    return retriever, llm, prompt_template

def answer_question(retriever, llm, prompt_template, question):
    """Answer a question using RAG."""
    # Retrieve relevant documents
    docs = retrieve_documents(retriever, question)
    
    # Combine context
    context = "\n\n".join([doc.page_content for doc in docs])
    
    # Generate answer
    answer = generate_answer(llm, prompt_template, context, question)
    
    return answer, docs

def main():
    """Main function."""
    # Build RAG system
    retriever, llm, prompt_template = build_rag_system()
    
    if not retriever:
        return
    
    # Interactive Q&A
    print("\n" + "=" * 60)
    print("Ask questions (type 'quit' to exit)")
    print("=" * 60)
    
    while True:
        question = input("\n❓ Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if not question:
            continue
        
        print("\n🔍 Retrieving relevant information...")
        answer, sources = answer_question(retriever, llm, prompt_template, question)
        
        print("\n" + "-" * 60)
        print("💡 Answer:")
        print("-" * 60)
        print(answer)
        
        if sources:
            print("\n📚 Sources:")
            for i, source in enumerate(sources, 1):
                print(f"{i}. {source.metadata.get('source', 'Unknown')}")

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Functionality
1. Add documents to `documents/` folder
2. Run: `python main.py`
3. Wait for system to build
4. Ask a question about your documents
5. Verify answer is relevant and accurate

### Test 2: Document Updates
1. Add new documents to folder
2. Delete vector_db folder
3. Run again to rebuild with new documents
4. Verify new information is accessible

---

## Troubleshooting

### Problem: "No documents found"
**Solution:** Ensure documents are in `documents/` folder and are supported formats (PDF, TXT).

### Problem: Answers not accurate
**Solution:** 
- Increase `TOP_K` to retrieve more chunks
- Adjust `CHUNK_SIZE` for better context
- Add more relevant documents

### Problem: Slow retrieval
**Solution:** Use GPU for embeddings or reduce document size.

---

## Next Steps & Enhancements

1. **Hybrid Search** - Combine semantic and keyword search
2. **Re-ranking** - Re-rank retrieved results for better accuracy
3. **Metadata Filtering** - Filter by document type, date, etc.
4. **Web Interface** - Add Streamlit UI
5. **Multi-Modal RAG** - Support images and other media
6. **Evaluation Metrics** - Add RAG evaluation framework

---

## Summary

You've built a complete RAG system from scratch that:
✅ **Processes Documents** - Loads and chunks documents  
✅ **Creates Embeddings** - Generates vector representations  
✅ **Stores Vectors** - Maintains searchable vector database  
✅ **Retrieves Context** - Finds relevant information  
✅ **Generates Answers** - Creates context-aware responses  

**Congratulations!** 🎉 You now understand how RAG works end-to-end.

---

## Additional Resources

- [LangChain RAG Documentation](https://python.langchain.com/docs/use_cases/question_answering/)
- [Vector Database Guide](https://www.pinecone.io/learn/vector-database/)
- [Embeddings Explained](https://platform.openai.com/docs/guides/embeddings)

Happy building! 🚀
