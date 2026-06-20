---
name: debugging-rag-issues
description: Use ONLY when troubleshooting RAG system failures, diagnosing poor retrieval quality, investigating embedding mismatches, fixing context relevance issues, or analyzing LLM response problems.
---

# Debugging RAG Issues Skill

This skill provides systematic approaches to diagnosing and fixing problems in RAG systems.

## Common RAG Issues

### Poor Retrieval Quality
**Symptoms**: Retrieved documents aren't relevant to queries

**Diagnosis Steps**:
1. Check embedding model consistency (same model for indexing & querying)
2. Verify chunking strategy isn't fragmenting important context
3. Test with known good queries/documents
4. Inspect metadata filtering - might be too restrictive
5. Compare similarity scores across top-k results

**Solutions**:
- Adjust chunk size/overlap
- Reindex with consistent embedding model
- Implement reranking to improve top-k results
- Review metadata filtering logic

### Stale or Incorrect Data
**Symptoms**: System returns outdated information

**Diagnosis Steps**:
1. Verify vector database persistence
2. Check last update timestamps
3. Confirm new documents were successfully added
4. Test CRUD operations (Create, Read, Update, Delete)

**Solutions**:
- Implement update timestamps
- Add data validation checks
- Test full indexing pipeline

### LLM Response Issues
**Symptoms**: Generated answers are wrong despite good context

**Diagnosis Steps**:
1. Verify context is actually being passed to LLM
2. Check context format and structure
3. Test LLM separately with static context
4. Review system prompt and instructions
5. Check token limits aren't truncating context

**Solutions**:
- Log full prompt sent to LLM
- Simplify system message
- Adjust context window management
- Implement context truncation intelligently

### Embedding Mismatches
**Symptoms**: Query and document embeddings incompatible

**Diagnosis Steps**:
1. Confirm embedding dimensions match
2. Verify same embedding model used for both
3. Check for encoding differences (UTF-8, normalization)
4. Test embedding consistency with identical inputs

**Solutions**:
- Use same embedding model everywhere
- Normalize text consistently
- Reindex all documents if model changes

## Debugging Checklist

- [ ] Verify vector database connectivity and status
- [ ] Check embedding model version consistency
- [ ] Inspect sample documents and their embeddings
- [ ] Test similarity search with known good examples
- [ ] Review chunk size and overlap settings
- [ ] Verify metadata is correctly stored and accessible
- [ ] Test end-to-end flow with logging at each step
- [ ] Check LLM API keys and connection
- [ ] Validate prompt structure and context inclusion
- [ ] Monitor for token limit issues

## When to Use

Use this skill when:
- Retrieval results are irrelevant or missing
- Vector database queries fail
- Embedding indices become corrupted
- LLM generates incorrect answers
- Debugging system reliability issues
- Investigating performance degradation

## Debugging Tools & Techniques

- Log retrieval results with scores
- Visualize embeddings in 2D/3D space
- Compare embeddings side-by-side
- Unit test chunking logic independently
- Mock LLM responses for integration testing
- Monitor vector database size and performance

## References

- Vector database documentation
- Embedding model documentation
- LLM API error codes and troubleshooting
