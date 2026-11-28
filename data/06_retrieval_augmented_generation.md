# Retrieval-Augmented Generation (RAG)

Retrieval-Augmented Generation is a technique that improves the answers of a large language model by giving it relevant documents at query time. Instead of relying only on knowledge stored in its weights, the model is shown passages retrieved from an external knowledge base and is asked to answer using them.

RAG addresses three weaknesses of standalone LLMs: their knowledge has a cutoff date, they cannot see private or domain-specific documents, and they sometimes hallucinate facts. By grounding answers in retrieved text, RAG makes answers more accurate, more current, and easier to verify through citations.

A basic RAG pipeline has two phases. In the indexing phase, documents are loaded, split into chunks, converted into dense vector embeddings by an embedding model, and stored in a vector database or index such as FAISS, Chroma, or Pinecone. In the query phase, the user's question is embedded with the same model, the most similar chunks are retrieved using cosine similarity or inner product, and those chunks are inserted into a prompt that the LLM uses to generate the final answer.

Chunking strategy strongly affects quality. Chunks that are too large dilute relevance and waste the context window; chunks that are too small lose context. A chunk overlap of 10 to 20 percent helps preserve sentences that fall on boundaries.

Advanced variants include hybrid retrieval, which combines keyword search such as BM25 with dense vector search; re-ranking, where a cross-encoder rescores candidate passages; query rewriting; and Graph RAG, which retrieves over a knowledge graph of entities and relations. RAG systems are evaluated on retrieval quality, using metrics such as recall@k and mean reciprocal rank, and on answer quality, using faithfulness and answer relevance.
