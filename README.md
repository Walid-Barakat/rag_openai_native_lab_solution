# RAG with OpenAI Native APIs - Lab Solution

This repository is a complete beginner-friendly solution for the **LAB | RAG with OpenAI (Native Implementation)** assignment. It includes a runnable Python script, a workflow notebook, helper files, sample documents, source tracking, citations, and a one-paragraph `lab_summary.md`.

## What this lab needs

The lab asks for a complete RAG pipeline using OpenAI's APIs directly: load and chunk documents, create embeddings with `text-embedding-3-small` or `text-embedding-3-large`, store embeddings with text, retrieve top chunks by cosine similarity, and answer questions with the OpenAI Chat Completions API. This project implements those requirements in Python.

Anthropic is **not required** for this lab. A Codex-specific key is **not required**. You only need an OpenAI API key in `OPENAI_API_KEY`.

## Folder structure

```text
rag_openai_native_lab_solution/
├── README.md
├── lab_summary.md
├── example_queries.md
├── requirements.txt
├── .env.example
├── .gitignore
├── rag_openai_native.py
├── notebooks/
│   └── rag_openai_native_workflow.ipynb
├── scripts/
│   └── check_environment.py
├── src/
│   ├── __init__.py
│   ├── chunking.py
│   ├── config.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── models.py
│   ├── rag_pipeline.py
│   └── vector_store.py
└── data/
    ├── documents/
    │   ├── rag_basics.md
    │   ├── embedding_notes.md
    │   └── client_support_policy.txt
    ├── outputs/
    └── vector_store/
```

## Beginner setup on VS Code for Mac M-series

These steps are written for a Mac with Apple Silicon. They use standard macOS terminal commands.

### 1. Open the project in VS Code

Unzip this folder, then open VS Code.

From Terminal:

```bash
cd path/to/rag_openai_native_lab_solution
code .
```

If `code .` is not available, open VS Code, press `Cmd + Shift + P`, search for `Shell Command: Install 'code' command in PATH`, run it, then try again.

### 2. Create and activate a Python virtual environment

In the VS Code terminal:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m ipykernel install --user --name rag-openai-native --display-name "Python (rag-openai-native)"
```

Recommended Python: **3.11 or newer**.

### 3. Add your API key

```bash
cp .env.example .env
```

Open `.env` in VS Code and replace:

```text
OPENAI_API_KEY=sk-your-openai-api-key-here
```

with your real OpenAI API key.

Do not commit `.env` to GitHub.

### 4. Check the environment

```bash
python scripts/check_environment.py
```

You should see your Python path inside `.venv`, package versions, and `OPENAI_API_KEY: present`.

### 5. Build the vector store

The sample documents are already in `data/documents/`.

```bash
python rag_openai_native.py --build
```

This creates:

```text
data/vector_store/embeddings.npy
data/vector_store/chunks.jsonl
```

These files are generated artifacts and are ignored by Git.

### 6. Ask a question

```bash
python rag_openai_native.py --ask "What are the main steps in a simple RAG pipeline?"
```

You should receive an answer with source labels like `[S1]` and a `SOURCES` section.

### 7. Run the notebook

Open:

```text
notebooks/rag_openai_native_workflow.ipynb
```

In the top-right kernel selector, choose:

```text
Python (rag-openai-native)
```

Run the notebook cells from top to bottom.

## How to use your own documents

Place your `.txt`, `.md`, or `.pdf` files in:

```text
data/documents/
```

Then rebuild:

```bash
python rag_openai_native.py --build
```

Then ask:

```bash
python rag_openai_native.py --ask "Your question here"
```

## Common fixes

If packages are missing, make sure the virtual environment is active:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

If VS Code uses the wrong Python, select the interpreter manually: press `Cmd + Shift + P`, choose `Python: Select Interpreter`, then select the interpreter inside `.venv`.

If the API key is missing, confirm `.env` exists at the repository root and contains `OPENAI_API_KEY=...`.

If retrieved chunks are not relevant, try increasing `TOP_K`, lowering `CHUNK_SIZE`, or adding more specific source documents.

## GitHub submission steps

```bash
git init
git add README.md lab_summary.md example_queries.md requirements.txt .env.example .gitignore rag_openai_native.py notebooks scripts src data/documents
git commit -m "Complete native OpenAI RAG lab solution"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/rag-openai-native-lab.git
git push -u origin main
```

Submit the GitHub repository URL in the lab page.
