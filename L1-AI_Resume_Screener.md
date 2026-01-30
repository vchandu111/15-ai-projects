# L1: AI Resume Screener - Complete Implementation Guide

A beginner-friendly guide to building an AI-powered resume screening system that automatically evaluates resumes and provides feedback.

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
An AI-powered resume screening system that analyzes resumes, extracts key information, evaluates candidates against job requirements, and provides structured feedback.

### Example Use Cases
- Automatically screen resumes for job postings
- Extract key information (skills, experience, education)
- Match candidates to job requirements
- Generate candidate summaries and scores

### How It Works
1. Upload a resume (PDF or text)
2. Extract text and structure from resume
3. Analyze content using LLM
4. Match against job requirements
5. Generate evaluation report with scores

### Key Features
- **Resume Parsing** - Extract information from various formats
- **Skill Extraction** - Identify technical and soft skills
- **Experience Analysis** - Evaluate work history
- **Job Matching** - Compare against job requirements
- **Scoring System** - Provide quantitative evaluation

---

## Prerequisites

### Required Knowledge
- Basic Python programming
- Understanding of LLM concepts
- Basic knowledge of resume formats

### Required Software
- Python 3.8 or higher
- pip (Python package installer)

### Required Accounts
- OpenAI API account (or alternative LLM provider)

---

## Project Structure

```
resume-screener/
│
├── resumes/                 # Store resume files here
│   ├── candidate1.pdf
│   └── candidate2.pdf
│
├── job_descriptions/        # Store job descriptions
│   └── job_posting.txt
│
├── .env                    # API keys
│
├── requirements.txt        # Dependencies
│
├── config.py              # Configuration
│
├── resume_parser.py       # Resume parsing logic
│
├── evaluator.py           # Evaluation logic
│
├── main.py                # Main application
│
└── README.md              # This file
```

---

## Step-by-Step Implementation

### Step 1: Set Up Project Environment

```bash
mkdir resume-screener
cd resume-screener
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
mkdir resumes job_descriptions
```

### Step 2: Install Dependencies

Create `requirements.txt`:
```txt
langchain==0.1.0
openai==1.10.0
pypdf2==3.0.1
python-docx==1.1.0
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
RESUMES_DIR = "resumes"
JOB_DESCRIPTIONS_DIR = "job_descriptions"
MODEL_NAME = "gpt-3.5-turbo"
TEMPERATURE = 0.3
```

### Step 5: Create Resume Parser

Create `resume_parser.py`:
```python
import os
import re
from pypdf import PdfReader
from docx import Document

def extract_text_from_pdf(file_path):
    """Extract text from PDF resume."""
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return ""

def extract_text_from_docx(file_path):
    """Extract text from DOCX resume."""
    try:
        doc = Document(file_path)
        text = "\n".join([para.text for para in doc.paragraphs])
        return text
    except Exception as e:
        print(f"Error reading DOCX: {e}")
        return ""

def parse_resume(file_path):
    """Parse resume and extract text."""
    if file_path.endswith('.pdf'):
        return extract_text_from_pdf(file_path)
    elif file_path.endswith('.docx'):
        return extract_text_from_docx(file_path)
    elif file_path.endswith('.txt'):
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file format: {file_path}")

def extract_basic_info(resume_text):
    """Extract basic information using regex patterns."""
    info = {
        'email': None,
        'phone': None,
        'name': None
    }
    
    # Extract email
    email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
    emails = re.findall(email_pattern, resume_text)
    if emails:
        info['email'] = emails[0]
    
    # Extract phone
    phone_pattern = r'(\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'
    phones = re.findall(phone_pattern, resume_text)
    if phones:
        info['phone'] = phones[0]
    
    return info
```

### Step 6: Create Evaluator

Create `evaluator.py`:
```python
from langchain.llms import OpenAI
from langchain.prompts import PromptTemplate
from config import OPENAI_API_KEY, MODEL_NAME, TEMPERATURE

def create_evaluation_prompt():
    """Create prompt for resume evaluation."""
    template = """You are an expert resume screener. Analyze the following resume and job description, then provide a comprehensive evaluation.

Resume:
{resume}

Job Description:
{job_description}

Evaluate the candidate on the following criteria:
1. Skills Match (0-10): How well do their skills match the job requirements?
2. Experience Relevance (0-10): How relevant is their work experience?
3. Education Match (0-10): Does their education meet the requirements?
4. Overall Fit (0-10): Overall suitability for the role

Provide your evaluation in the following format:
SKILLS_SCORE: [score]
EXPERIENCE_SCORE: [score]
EDUCATION_SCORE: [score]
OVERALL_SCORE: [score]

STRENGTHS:
- [strength 1]
- [strength 2]
- [strength 3]

WEAKNESSES:
- [weakness 1]
- [weakness 2]

RECOMMENDATION: [Brief recommendation - HIRE/MAYBE/REJECT]

DETAILED_ANALYSIS:
[Detailed analysis paragraph]
"""
    
    return PromptTemplate(
        template=template,
        input_variables=["resume", "job_description"]
    )

def evaluate_resume(resume_text, job_description):
    """Evaluate resume against job description."""
    llm = OpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=TEMPERATURE,
        model_name=MODEL_NAME
    )
    
    prompt = create_evaluation_prompt()
    formatted_prompt = prompt.format(
        resume=resume_text[:3000],  # Limit length
        job_description=job_description[:2000]
    )
    
    response = llm(formatted_prompt)
    return parse_evaluation_response(response)

def parse_evaluation_response(response):
    """Parse evaluation response into structured format."""
    evaluation = {
        'skills_score': 0,
        'experience_score': 0,
        'education_score': 0,
        'overall_score': 0,
        'strengths': [],
        'weaknesses': [],
        'recommendation': 'MAYBE',
        'detailed_analysis': ''
    }
    
    lines = response.split('\n')
    current_section = None
    
    for line in lines:
        line = line.strip()
        if 'SKILLS_SCORE:' in line:
            evaluation['skills_score'] = extract_score(line)
        elif 'EXPERIENCE_SCORE:' in line:
            evaluation['experience_score'] = extract_score(line)
        elif 'EDUCATION_SCORE:' in line:
            evaluation['education_score'] = extract_score(line)
        elif 'OVERALL_SCORE:' in line:
            evaluation['overall_score'] = extract_score(line)
        elif 'STRENGTHS:' in line:
            current_section = 'strengths'
        elif 'WEAKNESSES:' in line:
            current_section = 'weaknesses'
        elif 'RECOMMENDATION:' in line:
            evaluation['recommendation'] = extract_recommendation(line)
        elif 'DETAILED_ANALYSIS:' in line:
            current_section = 'analysis'
        elif line.startswith('-') and current_section in ['strengths', 'weaknesses']:
            evaluation[current_section].append(line[1:].strip())
        elif current_section == 'analysis' and line:
            evaluation['detailed_analysis'] += line + ' '
    
    evaluation['detailed_analysis'] = evaluation['detailed_analysis'].strip()
    return evaluation

def extract_score(line):
    """Extract score from line."""
    import re
    match = re.search(r'(\d+)', line)
    return int(match.group(1)) if match else 0

def extract_recommendation(line):
    """Extract recommendation from line."""
    if 'HIRE' in line.upper():
        return 'HIRE'
    elif 'REJECT' in line.upper():
        return 'REJECT'
    return 'MAYBE'
```

### Step 7: Create Main Application

Create `main.py`:
```python
import os
from resume_parser import parse_resume, extract_basic_info
from evaluator import evaluate_resume
from config import RESUMES_DIR, JOB_DESCRIPTIONS_DIR

def load_job_description(filename):
    """Load job description from file."""
    file_path = os.path.join(JOB_DESCRIPTIONS_DIR, filename)
    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()

def screen_resume(resume_path, job_description):
    """Screen a single resume."""
    print(f"\nScreening: {os.path.basename(resume_path)}")
    print("=" * 60)
    
    # Parse resume
    resume_text = parse_resume(resume_path)
    basic_info = extract_basic_info(resume_text)
    
    print(f"Name: {basic_info.get('name', 'Not found')}")
    print(f"Email: {basic_info.get('email', 'Not found')}")
    print(f"Phone: {basic_info.get('phone', 'Not found')}")
    
    # Evaluate
    print("\nEvaluating resume...")
    evaluation = evaluate_resume(resume_text, job_description)
    
    # Display results
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nSkills Score: {evaluation['skills_score']}/10")
    print(f"Experience Score: {evaluation['experience_score']}/10")
    print(f"Education Score: {evaluation['education_score']}/10")
    print(f"Overall Score: {evaluation['overall_score']}/10")
    
    print(f"\nRecommendation: {evaluation['recommendation']}")
    
    print("\nStrengths:")
    for strength in evaluation['strengths']:
        print(f"  ✓ {strength}")
    
    print("\nWeaknesses:")
    for weakness in evaluation['weaknesses']:
        print(f"  ✗ {weakness}")
    
    print(f"\nDetailed Analysis:\n{evaluation['detailed_analysis']}")
    
    return evaluation

def main():
    """Main function."""
    print("=" * 60)
    print("📄 AI Resume Screener")
    print("=" * 60)
    
    # Get job description
    job_files = [f for f in os.listdir(JOB_DESCRIPTIONS_DIR) if f.endswith('.txt')]
    if not job_files:
        print("No job descriptions found! Add a .txt file to 'job_descriptions' folder.")
        return
    
    print("\nAvailable job descriptions:")
    for i, job_file in enumerate(job_files, 1):
        print(f"{i}. {job_file}")
    
    choice = input("\nSelect job description (number): ").strip()
    try:
        selected_job = job_files[int(choice) - 1]
        job_description = load_job_description(selected_job)
    except:
        print("Invalid selection!")
        return
    
    # Get resumes
    resume_files = [f for f in os.listdir(RESUMES_DIR) 
                    if f.endswith(('.pdf', '.docx', '.txt'))]
    
    if not resume_files:
        print("No resumes found! Add resume files to 'resumes' folder.")
        return
    
    print(f"\nFound {len(resume_files)} resume(s)")
    
    # Screen each resume
    results = []
    for resume_file in resume_files:
        resume_path = os.path.join(RESUMES_DIR, resume_file)
        evaluation = screen_resume(resume_path, job_description)
        results.append({
            'filename': resume_file,
            'evaluation': evaluation
        })
    
    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for result in sorted(results, key=lambda x: x['evaluation']['overall_score'], reverse=True):
        print(f"{result['filename']}: {result['evaluation']['overall_score']}/10 - {result['evaluation']['recommendation']}")

if __name__ == "__main__":
    main()
```

---

## Testing Your Application

### Test 1: Prepare Test Data
1. Create a job description file in `job_descriptions/`
2. Add sample resumes to `resumes/` folder
3. Run: `python main.py`

### Test 2: Verify Evaluation
- Check that scores are reasonable (0-10)
- Verify strengths and weaknesses are identified
- Ensure recommendation is appropriate

---

## Troubleshooting

### Problem: Resume parsing fails
**Solution:** Ensure PDFs are text-searchable, not just images. Use OCR if needed.

### Problem: Evaluation is inconsistent
**Solution:** Adjust temperature in config.py (lower = more consistent).

### Problem: API rate limits
**Solution:** Add delays between requests or upgrade API plan.

---

## Next Steps & Enhancements

1. **Batch Processing** - Screen multiple resumes at once
2. **Database Storage** - Store evaluations in database
3. **Web Interface** - Create Streamlit/Gradio UI
4. **Skill Extraction** - Better skill identification
5. **Comparison View** - Compare multiple candidates side-by-side
6. **Export Reports** - Generate PDF evaluation reports

---

## Summary

You've built an AI resume screener that:
✅ **Parses Resumes** - Extracts text from various formats  
✅ **Evaluates Candidates** - Scores against job requirements  
✅ **Provides Feedback** - Detailed strengths and weaknesses  
✅ **Makes Recommendations** - Hire/Maybe/Reject suggestions  

Happy screening! 🚀
