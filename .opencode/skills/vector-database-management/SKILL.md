---
name: vector-database-management
description: Use when working with vector databases like Chroma, implementing data persistence, managing embeddings, handling CRUD operations, or optimizing vector storage and queries.
---

# Vector Database Management Skill

This skill covers managing vector databases for storing and querying embeddings efficiently.

## Vector Database Fundamentals

### Key Concepts
- **Collections**: Logical groupings of vectors (like tables)
- **Embeddings**: High-dimensional vectors representing text/data
- **Metadata**: Associated information with each embedding
- **Distance metrics**: Similarity measures (cosine, L2, etc.)

### Common Operations

#### Creating Collections
```python
import chromadb

client = chromadb.Client()
collection = client.create_collection(
    name="documents",
    metadata={"hnsw:space": "cosine"}
)
```

#### Adding Documents
```python
collection.add(
    ids=["doc1", "doc2"],
    embeddings=[[1.1, 2.3], [4.5, 6.9]],
    documents=["text1", "text2"],
    metadatas=[{"source": "file1"}, {"source": "file2"}]
)
```

#### Querying
```python
results = collection.query(
    query_embeddings=[[1.1, 2.3]],
    n_results=5,
    where={"source": "file1"}
)
```

#### Updating & Deleting
```python
collection.update(ids=["doc1"], documents=["updated text"])
collection.delete(ids=["doc2"])
```

## Management Tasks

- **Index optimization**: Rebuilding indexes for performance
- **Data persistence**: Saving/loading collections
- **Batch operations**: Efficient bulk imports
- **Filtering**: Metadata-based query filtering
- **Performance monitoring**: Query latency and throughput

## When to Use

Use this skill when:
- Setting up vector storage infrastructure
- Optimizing database queries or performance
- Managing large-scale embedding collections
- Implementing semantic search
- Debugging vector database issues

## References

- Chroma: Open-source vector database
- Pinecone: Managed vector database service
- Weaviate: GraphQL-based vector database
