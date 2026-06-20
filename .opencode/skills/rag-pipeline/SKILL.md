---
name: rag-pipeline
description: Use when building or improving RAG (Retrieval-Augmented Generation) pipelines, optimizing document chunking, implementing semantic search, or integrating LLMs with retrieved context.
---

# RAG Pipeline Skill

This skill covers building and optimizing Retrieval-Augmented Generation pipelines that combine document retrieval with language models.

## Core Components

### Document Processing
- **Chunking strategies**: Fixed size, semantic, or recursive chunking
- **Text cleaning**: Removing noise, normalizing formats
- **Metadata extraction**: Tags, summaries, or source information

### Vector Embeddings
- **Embedding models**: OpenAI, HuggingFace, or local models
- **Vectorization pipeline**: Converting documents to vectors
- **Storage optimization**: Index management and pruning

### Retrieval Strategies
- **Similarity search**: Finding top-k relevant documents
- **Reranking**: Post-retrieval filtering and ranking
- **Context assembly**: Building context for the LLM prompt

### Integration with LLM
- **Prompt engineering**: Structuring queries for the model
- **Context window management**: Handling token limits
- **Response generation**: Generating answers from retrieved context

## Common Workflow

```python
# 1. Load and chunk documents
documents = load_documents()
chunks = chunk_documents(documents, chunk_size=512)

# 2. Generate embeddings
embeddings = embed_chunks(chunks)

# 3. Store in vector database
vector_db.add(chunks, embeddings)

# 4. Retrieve relevant context
query_embedding = embed_query(user_query)
context = vector_db.search(query_embedding, top_k=5)

# 5. Generate answer with context
answer = llm.generate(prompt=f"Context: {context}\nQuestion: {user_query}")
```

## When to Use

Use this skill when:
- Building a question-answering system
- Optimizing retrieval accuracy
- Improving context relevance
- Handling large document collections
- Tuning chunking or embedding strategies

## References

- Vector database libraries: Chroma, Pinecone, Weaviate
- Embedding models: OpenAI, Sentence Transformers, LLaMA
- LLM frameworks: LangChain, LlamaIndex, OpenAI API
