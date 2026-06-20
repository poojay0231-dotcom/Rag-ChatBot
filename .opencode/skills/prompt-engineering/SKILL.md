---
name: prompt-engineering
description: Use when crafting effective prompts, implementing few-shot learning, optimizing context inclusion, refining system messages, or improving LLM response quality and consistency.
---

# Prompt Engineering Skill

This skill focuses on crafting effective prompts to get better responses from language models.

## Prompt Structure Principles

### Essential Components
1. **Role/Context**: Define what the model should act as
2. **Instructions**: Clear, specific task description
3. **Examples**: Few-shot demonstrations (optional but effective)
4. **Constraints**: Output format, tone, length requirements
5. **Context**: Background information or retrieved documents

### Example Structure

```
You are a technical documentation expert. 

Your task is to write clear, concise documentation for the following API endpoint.

Examples:
- Input: POST /api/users - Create a new user
  Output: [Clear, well-formatted doc section]

- Input: GET /api/users/{id} - Retrieve user by ID
  Output: [Clear, well-formatted doc section]

Requirements:
- Use markdown format
- Include parameters and return types
- Keep explanations under 100 words
- Add real-world usage examples

Now document this endpoint:
{endpoint_description}
```

## Optimization Techniques

### Few-Shot Learning
Provide 2-3 examples of correct outputs to guide the model's behavior.

### Chain-of-Thought
Ask the model to "think step by step" for complex reasoning tasks.

### Role Definition
Specify expertise: "You are a Python expert" vs generic prompts.

### Context Inclusion
For RAG systems, structure retrieved documents clearly in the prompt.

### Output Formatting
Specify exact format needed: JSON, bullet points, markdown, etc.

## Common Patterns for RAG

```
Based on the following context, answer the question.

Context:
{retrieved_documents}

Question: {user_question}

Answer (keep under 200 words, cite sources):
```

## When to Use

Use this skill when:
- LLM responses lack quality or consistency
- Need to optimize few-shot examples
- Structuring prompts for RAG systems
- Improving answer relevance in chatbots
- Refining system messages and instructions

## References

- OpenAI Prompt Engineering Guide
- Few-shot learning techniques
- Chain-of-thought reasoning
- Prompt injection prevention
