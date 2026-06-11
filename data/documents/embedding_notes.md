# Embedding Notes

An embedding is a numeric representation of text. Similar pieces of text usually have vectors that are close to each other under a similarity metric such as cosine similarity. In a RAG system, the query embedding is compared with document chunk embeddings to find context that is likely to answer the user's question.

Batching embedding requests is helpful because it reduces request overhead. A production system should also cache embeddings for unchanged text so that the same chunks are not embedded repeatedly. Smaller embedding models are often cheaper and faster, while larger models may improve retrieval quality for some workloads.

Chunk overlap can improve retrieval because important sentences near a chunk boundary may appear in both neighboring chunks. Too much overlap increases cost and duplicated context, so the overlap should be smaller than the chunk size.
