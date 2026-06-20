"""
LLM-based Find-Retrieve-Answer workflow for document Q&A.
Implements the iterative approach from Mozilla.ai lightweight RAG blueprint.
"""

import re
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any

FIND_PROMPT = """You are given a list of document section titles and a user question.
Your task is to identify which section title is most relevant to the question.
Return ONLY the exact section title from the list - nothing else.

Section titles:
{SECTIONS}

Question: {QUESTION}

Most relevant section title:"""

ANSWER_PROMPT = """You are a helpful assistant answering questions based on the provided document context.
Use ONLY the information below to answer the question. If the context doesn't contain
enough information to answer, say "I need more info" and nothing else.

Context:
{CONTEXT}

Question: {QUESTION}

Answer:"""


@dataclass
class AnswerResult:
    answer: str = ""
    sources: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    retrieval_info: dict[str, Any] = field(default_factory=dict)


class DocumentRetriever:
    """Retrieves relevant document sections using simple keyword matching."""

    def __init__(self, sections: list[dict[str, Any]]):
        self.sections = sections

    def retrieve(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.sections:
            return []
        query_terms = set(re.findall(r"\w+", query.lower()))
        scored = []
        for sec in self.sections:
            content = sec.get("content", "")
            title = sec.get("title", "")
            text = (title + " " + content).lower()
            term_matches = sum(1 for t in query_terms if t in text)
            scored.append((term_matches, sec))
        scored.sort(key=lambda x: -x[0])
        return [s[1] for s in scored[:top_k] if s[0] > 0]


class PromptBuilder:
    """Builds prompts for the LLM."""

    @staticmethod
    def build_find_prompt(section_titles: list[str], question: str) -> list[dict[str, str]]:
        titles_str = "\n".join(f"- {t}" for t in section_titles)
        return [
            {"role": "system", "content": FIND_PROMPT.format(SECTIONS=titles_str, QUESTION=question)},
            {"role": "user", "content": question},
        ]

    @staticmethod
    def build_answer_prompt(context: str, question: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": ANSWER_PROMPT.format(CONTEXT=context, QUESTION=question)},
            {"role": "user", "content": question},
        ]


class DocumentQAWorkflow:
    def __init__(
        self,
        sections: list[dict[str, Any]],
        llm_manager,
        retrieval_top_k: int = 5,
        context_max_length: int = 4000,
    ):
        self.sections = sections
        self.llm_manager = llm_manager
        self.retrieval_top_k = retrieval_top_k
        self.context_max_length = context_max_length
        self.retriever = DocumentRetriever(sections)
        self.prompt_builder = PromptBuilder()

    def answer_question(self, question: str) -> AnswerResult:
        try:
            retrieved = self.retriever.retrieve(question, self.retrieval_top_k)
            if not retrieved:
                return AnswerResult(
                    answer="I couldn't find any relevant sections in the documents to answer your question.",
                    sources=[],
                    confidence=0.0,
                    retrieval_info={"total_matched": 0, "sections_used": 0, "search_terms": []},
                )

            context_parts: list[str] = []
            sources = []
            for sec in retrieved:
                content = sec.get("content", "")
                if len("\n\n".join([*context_parts, content])) > self.context_max_length:
                    remaining = self.context_max_length - len("\n\n".join(context_parts))
                    if remaining > 100:
                        context_parts.append(content[:remaining])
                    break
                context_parts.append(content)
                sources.append(
                    {
                        "title": sec.get("title", "Untitled"),
                        "file": sec.get("file_name", "Unknown"),
                        "page": sec.get("page_number", 1),
                    }
                )

            context = "\n\n".join(context_parts)
            messages = self.prompt_builder.build_answer_prompt(context, question)
            response = self.llm_manager.chat(messages)

            return AnswerResult(
                answer=response,
                sources=sources,
                confidence=0.8 if "I need more info" not in response else 0.2,
                retrieval_info={
                    "total_matched": len(retrieved),
                    "sections_used": len(context_parts),
                    "search_terms": list(set(re.findall(r"\w+", question.lower()))),
                },
            )
        except Exception as e:
            return AnswerResult(
                answer=f"Generation Error: {e}", sources=[], confidence=0.0, retrieval_info={"error": str(e)}
            )

    def stream_answer_question(
        self, question: str
    ) -> Generator[tuple[str, list[dict[str, Any]], dict[str, Any]], None, None]:
        try:
            retrieved = self.retriever.retrieve(question, self.retrieval_top_k)
            if not retrieved:
                yield (
                    "I couldn't find any relevant sections in the documents to answer your question.",
                    [],
                    {"total_matched": 0, "sections_used": 0, "search_terms": []},
                )
                return

            context_parts: list[str] = []
            sources = []
            for sec in retrieved:
                content = sec.get("content", "")
                if len("\n\n".join([*context_parts, content])) > self.context_max_length:
                    remaining = self.context_max_length - len("\n\n".join(context_parts))
                    if remaining > 100:
                        context_parts.append(content[:remaining])
                    break
                context_parts.append(content)
                sources.append(
                    {
                        "title": sec.get("title", "Untitled"),
                        "file": sec.get("file_name", "Unknown"),
                        "page": sec.get("page_number", 1),
                    }
                )

            context = "\n\n".join(context_parts)
            messages = self.prompt_builder.build_answer_prompt(context, question)
            full_response = []

            for chunk in self.llm_manager.stream_chat(messages):
                full_response.append(chunk)
                yield (
                    chunk,
                    sources,
                    {
                        "total_matched": len(retrieved),
                        "sections_used": len(context_parts),
                        "search_terms": list(set(re.findall(r"\w+", question.lower()))),
                    },
                )

        except Exception as e:
            yield f"Error: {e}", [], {"error": str(e)}
