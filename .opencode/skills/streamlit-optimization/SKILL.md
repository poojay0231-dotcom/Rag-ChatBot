---
name: streamlit-optimization
description: Use when optimizing Streamlit app performance, improving UI/UX, implementing caching, or refactoring component layouts. Covers @st.cache_data, session_state management, and layout efficiency.
---

# Streamlit Optimization Skill

This skill helps you optimize Streamlit applications for better performance, user experience, and maintainability.

## Key Areas

### Performance Optimization
- **Caching with `@st.cache_data`**: Reduce redundant computations
- **Session state management**: Persist data across reruns
- **Lazy loading**: Load resources only when needed

### UI/UX Improvements
- **Layout efficiency**: Use columns, tabs, and expanders effectively
- **Widget organization**: Group related controls logically
- **Loading indicators**: Provide feedback during long operations

### Common Patterns

```python
# Caching expensive operations
@st.cache_data
def load_model(model_name):
    return load_expensive_model(model_name)

# Using session_state for persistence
if 'counter' not in st.session_state:
    st.session_state.counter = 0

# Conditional rendering
if st.session_state.show_advanced:
    st.write("Advanced options...")
```

## When to Use

Use this skill when:
- The Streamlit app feels slow or unresponsive
- Need to persist values across reruns
- Want to improve the UI layout or organization
- Implementing complex user workflows
- Managing widget state and callbacks

## References

- [Streamlit Caching Documentation](https://docs.streamlit.io/library/advanced-features/caching)
- [Session State Guide](https://docs.streamlit.io/library/api-reference/session-state)
- [Streamlit Layout API](https://docs.streamlit.io/library/api-reference/layout)
