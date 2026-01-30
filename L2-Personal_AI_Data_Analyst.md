# L2: Personal AI Data Analyst - Complete Implementation Guide

A comprehensive guide to building an AI-powered data analyst that can understand, analyze, and visualize data using natural language queries.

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
An AI-powered data analyst that can read data files, understand their structure, answer questions about the data, generate insights, and create visualizations using natural language.

### Example Queries
- "What are the top 5 products by sales?"
- "Show me a trend of revenue over time"
- "What's the average customer age?"
- "Create a bar chart of sales by region"
- "Find outliers in the dataset"

### How It Works
1. Load data from CSV, Excel, or JSON files
2. Analyze data structure and statistics
3. Process natural language queries
4. Generate SQL-like queries or pandas operations
5. Execute analysis and create visualizations
6. Provide insights and explanations

### Key Features
- **Natural Language Queries** - Ask questions in plain English
- **Data Understanding** - Automatically understands data structure
- **Statistical Analysis** - Performs various statistical operations
- **Visualization** - Creates charts and graphs
- **Insight Generation** - Provides data-driven insights

---

## Prerequisites

### Required Knowledge
- Python programming (intermediate)
- Basic understanding of pandas and data analysis
- Knowledge of data visualization
- Familiarity with LLMs

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account

---

## Project Structure

```
ai-data-analyst/
│
├── data/                  # Store data files here
│   ├── sales.csv
│   └── customers.xlsx
│
├── outputs/               # Generated visualizations
│   └── (charts saved here)
│
├── .env                   # API keys
│
├── requirements.txt       # Dependencies
│
├── config.py             # Configuration
│
├── data_loader.py        # Data loading logic
│
├── data_analyzer.py     # Analysis logic
│
├── query_processor.py   # Natural language to code
│
├── visualizer.py        # Visualization generation
│
├── main.py              # Main application
│
└── README.md            # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir ai-data-analyst
cd ai-data-analyst
python3 -m venv venv
source venv/bin/activate
mkdir data outputs
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
openai==1.10.0
pandas==2.1.0
numpy==1.24.0
matplotlib==3.7.0
seaborn==0.12.0
openpyxl==3.1.0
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
DATA_DIR = "data"
OUTPUTS_DIR = "outputs"
MODEL_NAME = "gpt-3.5-turbo"
TEMPERATURE = 0.3
```

### Step 5: Create Data Loader

Create `data_loader.py`:
```python
import os
import pandas as pd
from config import DATA_DIR

def load_data_file(filename):
    """Load data file based on extension."""
    file_path = os.path.join(DATA_DIR, filename)
    
    if filename.endswith('.csv'):
        return pd.read_csv(file_path)
    elif filename.endswith('.xlsx') or filename.endswith('.xls'):
        return pd.read_excel(file_path)
    elif filename.endswith('.json'):
        return pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file type: {filename}")

def get_data_summary(df):
    """Get summary information about dataframe."""
    summary = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'null_counts': df.isnull().sum().to_dict(),
        'numeric_summary': df.describe().to_dict() if len(df.select_dtypes(include=['number']).columns) > 0 else {},
        'sample_rows': df.head(5).to_dict('records')
    }
    return summary

def list_available_datasets():
    """List all available data files."""
    if not os.path.exists(DATA_DIR):
        return []
    
    data_files = []
    for filename in os.listdir(DATA_DIR):
        if filename.endswith(('.csv', '.xlsx', '.xls', '.json')):
            data_files.append(filename)
    
    return data_files
```

### Step 6: Create Query Processor

Create `query_processor.py`:
```python
from openai import OpenAI
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE

def generate_python_code(query, data_summary):
    """Convert natural language query to Python pandas code."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    prompt = f"""You are a data analyst assistant. Convert the following natural language query into Python pandas code.

Data Summary:
- Columns: {data_summary['columns']}
- Data types: {data_summary['dtypes']}
- Shape: {data_summary['shape']}

Query: {query}

Generate Python code that:
1. Uses pandas DataFrame named 'df'
2. Answers the query
3. Returns the result in a variable called 'result'
4. If visualization is needed, use matplotlib or seaborn

Code only, no explanations:"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": "You are a Python data analysis expert. Generate only executable Python code."},
            {"role": "user", "content": prompt}
        ],
        temperature=TEMPERATURE,
        max_tokens=500
    )
    
    code = response.choices[0].message.content.strip()
    
    # Extract code block if present
    if "```python" in code:
        code = code.split("```python")[1].split("```")[0].strip()
    elif "```" in code:
        code = code.split("```")[1].split("```")[0].strip()
    
    return code

def generate_insights(df, analysis_result):
    """Generate insights from analysis result."""
    client = OpenAI(api_key=OPENAI_API_KEY)
    
    prompt = f"""Based on the following data analysis result, provide key insights and explanations in plain language.

Analysis Result:
{str(analysis_result)[:1000]}

Provide 3-5 key insights:"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=TEMPERATURE,
        max_tokens=300
    )
    
    return response.choices[0].message.content.strip()
```

### Step 7: Create Data Analyzer

Create `data_analyzer.py`:
```python
import pandas as pd
import numpy as np
from query_processor import generate_python_code, generate_insights

def execute_query(df, query, data_summary):
    """Execute natural language query on dataframe."""
    try:
        # Generate Python code
        code = generate_python_code(query, data_summary)
        
        # Execute code safely
        local_vars = {'df': df, 'pd': pd, 'np': np}
        exec(code, {"__builtins__": {}}, local_vars)
        
        # Get result
        if 'result' in local_vars:
            result = local_vars['result']
        else:
            # Try to get last expression
            result = local_vars.get('_', None)
        
        # Generate insights
        insights = generate_insights(df, result)
        
        return {
            'result': result,
            'code': code,
            'insights': insights,
            'success': True
        }
    
    except Exception as e:
        return {
            'result': None,
            'code': code if 'code' in locals() else '',
            'error': str(e),
            'success': False
        }
```

### Step 8: Create Visualizer

Create `visualizer.py`:
```python
import matplotlib.pyplot as plt
import seaborn as sns
import os
from config import OUTPUTS_DIR

def save_visualization(fig, filename):
    """Save matplotlib figure."""
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    filepath = os.path.join(OUTPUTS_DIR, filename)
    fig.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close(fig)
    return filepath

def create_visualization(df, chart_type, x_col, y_col=None, title=None):
    """Create common visualizations."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    if chart_type == 'bar':
        df.plot(kind='bar', x=x_col, y=y_col, ax=ax)
    elif chart_type == 'line':
        df.plot(kind='line', x=x_col, y=y_col, ax=ax)
    elif chart_type == 'scatter':
        df.plot(kind='scatter', x=x_col, y=y_col, ax=ax)
    elif chart_type == 'hist':
        df[x_col].hist(ax=ax)
    else:
        raise ValueError(f"Unsupported chart type: {chart_type}")
    
    if title:
        ax.set_title(title)
    
    plt.tight_layout()
    return fig
```

### Step 9: Create Main Application

Create `main.py`:
```python
from data_loader import load_data_file, get_data_summary, list_available_datasets
from data_analyzer import execute_query
from config import DATA_DIR

def main():
    """Main function."""
    print("=" * 60)
    print("📊 Personal AI Data Analyst")
    print("=" * 60)
    
    # List available datasets
    datasets = list_available_datasets()
    
    if not datasets:
        print(f"\nNo data files found in '{DATA_DIR}' folder.")
        print("Please add CSV, Excel, or JSON files.")
        return
    
    print(f"\nAvailable datasets:")
    for i, dataset in enumerate(datasets, 1):
        print(f"{i}. {dataset}")
    
    # Select dataset
    choice = input("\nSelect dataset (number): ").strip()
    try:
        selected_dataset = datasets[int(choice) - 1]
        df = load_data_file(selected_dataset)
        print(f"\n✓ Loaded {selected_dataset}")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {', '.join(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
    
    # Get data summary
    data_summary = get_data_summary(df)
    
    # Interactive query loop
    print("\n" + "=" * 60)
    print("Ask questions about your data (type 'quit' to exit)")
    print("Examples:")
    print("  - 'What are the top 5 rows?'")
    print("  - 'Show me average sales by region'")
    print("  - 'Create a bar chart of revenue'")
    print("=" * 60)
    
    while True:
        query = input("\n❓ Your query: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye! 👋")
            break
        
        if not query:
            continue
        
        # Execute query
        print("\n🔍 Analyzing data...")
        result = execute_query(df, query, data_summary)
        
        if result['success']:
            print("\n" + "-" * 60)
            print("📊 Result:")
            print("-" * 60)
            print(result['result'])
            
            print("\n💡 Insights:")
            print("-" * 60)
            print(result['insights'])
            
            print("\n💻 Generated Code:")
            print("-" * 60)
            print(result['code'])
        else:
            print(f"\n✗ Error: {result.get('error', 'Unknown error')}")
            if result.get('code'):
                print(f"\nGenerated code: {result['code']}")

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Basic Queries
1. Add a CSV file to `data/` folder
2. Run: `python main.py`
3. Select your dataset
4. Try: "Show me the first 5 rows"
5. Try: "What are the column names?"

### Test 2: Analysis Queries
- "What's the average of [numeric column]?"
- "Show me the top 10 [column] values"
- "Count how many rows have [condition]"

---

## Troubleshooting

### Problem: Code generation fails
**Solution:** Be more specific in queries. Include column names and operation types.

### Problem: Generated code has errors
**Solution:** The system will show the error. Refine your query or check data types.

---

## Next Steps & Enhancements

1. **Web Interface** - Streamlit dashboard
2. **Advanced Visualizations** - More chart types
3. **Data Cleaning** - Auto-detect and fix data issues
4. **Export Results** - Save analysis results
5. **Query History** - Save and replay queries
6. **Multi-Dataset** - Compare across datasets

---

## Summary

You've built a personal AI data analyst that:
✅ **Loads Data** - Handles multiple file formats  
✅ **Understands Queries** - Converts natural language to code  
✅ **Analyzes Data** - Performs various analyses  
✅ **Generates Insights** - Provides explanations  
✅ **Creates Visualizations** - Generates charts  

**Congratulations!** 🎉 You now have an AI-powered data analyst.

---

## Additional Resources

- [Pandas Documentation](https://pandas.pydata.org/)
- [Matplotlib Guide](https://matplotlib.org/)
- [Seaborn Tutorial](https://seaborn.pydata.org/)

Happy analyzing! 🚀
