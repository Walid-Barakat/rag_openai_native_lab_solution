# RAG Basics

Retrieval-Augmented Generation, often shortened to RAG, is a workflow where an application first retrieves relevant information from documents and then gives that retrieved context to a language model. The model uses the context to produce a grounded answer.

A simple RAG pipeline has four core steps. First, source documents are loaded from files such as Markdown, text, or PDF. Second, documents are split into smaller chunks so that each piece is easy to embed and retrieve. Third, each chunk is converted into an embedding vector and stored with metadata such as source file, page number, and chunk number. Fourth, a user question is embedded and compared against stored vectors so the most similar chunks can be sent to the chat model.

Citations matter in RAG because users need to know where the answer came from. A useful RAG answer should include labels such as [S1] or [S2] that point to the retrieved chunks. When the retrieved context does not contain an answer, the system should say that it does not have enough information instead of guessing.
