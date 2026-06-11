# Example queries and expected behavior

Run these after building the index:

```bash
python rag_openai_native.py --ask "What are the main steps in a simple RAG pipeline?"
python rag_openai_native.py --ask "Why should a RAG answer include citations?"
python rag_openai_native.py --ask "How does chunk overlap help retrieval?"
python rag_openai_native.py --ask "What should support agents do if an answer is uncertain?"
```

Expected behavior: the answer should use the sample documents in `data/documents/`, include source labels such as `[S1]`, and show a `SOURCES` section with file names, chunk numbers, and similarity scores.
