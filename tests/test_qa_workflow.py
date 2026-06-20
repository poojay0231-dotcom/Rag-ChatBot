from utils.qa_workflow import AnswerResult, DocumentRetriever, PromptBuilder


class TestAnswerResult:
    def test_default_values(self):
        result = AnswerResult()
        assert result.answer == ""
        assert result.sources == []
        assert result.confidence == 0.0
        assert result.retrieval_info == {}

    def test_custom_values(self):
        result = AnswerResult(
            answer="Test answer", sources=[{"title": "Src1"}], confidence=0.9, retrieval_info={"total_matched": 1}
        )
        assert result.answer == "Test answer"
        assert len(result.sources) == 1
        assert result.confidence == 0.9
        assert result.retrieval_info["total_matched"] == 1


class TestDocumentRetriever:
    def setup_method(self):
        self.sections = [
            {
                "title": "Introduction",
                "content": "This is the introduction section about machine learning.",
                "file_name": "doc.md",
                "page_number": 1,
                "section_id": "d_1",
                "level": 1,
            },
            {
                "title": "Methods",
                "content": "We used supervised learning methods for classification.",
                "file_name": "doc.md",
                "page_number": 2,
                "section_id": "d_2",
                "level": 1,
            },
            {
                "title": "Results",
                "content": "The results show 95% accuracy with the proposed method.",
                "file_name": "doc.md",
                "page_number": 3,
                "section_id": "d_3",
                "level": 1,
            },
        ]
        self.retriever = DocumentRetriever(self.sections)

    def test_retrieve_empty_sections(self):
        retriever = DocumentRetriever([])
        result = retriever.retrieve("test", top_k=5)
        assert result == []

    def test_retrieve_matches(self):
        result = self.retriever.retrieve("machine learning", top_k=5)
        assert len(result) > 0
        assert any("machine learning" in s["content"] for s in result)

    def test_retrieve_top_k(self):
        result = self.retriever.retrieve("learning method", top_k=2)
        assert len(result) <= 2

    def test_retrieve_no_match(self):
        result = self.retriever.retrieve("xyznonexistentkeyword", top_k=5)
        assert result == []

    def test_retrieve_ordering(self):
        result = self.retriever.retrieve("method", top_k=5)
        if len(result) >= 2:
            text0 = (result[0].get("title", "") + " " + result[0].get("content", "")).lower()
            first_score = sum(1 for t in ["method"] if t in text0)
            text1 = (result[1].get("title", "") + " " + result[1].get("content", "")).lower()
            second_score = sum(1 for t in ["method"] if t in text1)
            assert first_score >= second_score


class TestPromptBuilder:
    def test_build_find_prompt(self):
        titles = ["Introduction", "Methods", "Results"]
        question = "What is the best method?"
        messages = PromptBuilder.build_find_prompt(titles, question)
        assert len(messages) == 2
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert "Introduction" in messages[0]["content"]
        assert "Methods" in messages[0]["content"]
        assert question in messages[1]["content"]

    def test_build_answer_prompt(self):
        context = "This is the document context."
        question = "What is this about?"
        messages = PromptBuilder.build_answer_prompt(context, question)
        assert len(messages) == 2
        assert context in messages[0]["content"]
        assert question in messages[1]["content"]
        assert "I need more info" in messages[0]["content"]
