import tempfile
from pathlib import Path

from utils.document_processor import DocumentSection, PyMuPDFDocumentProcessor


class TestDocumentSection:
    def test_create_section(self):
        section = DocumentSection(
            title="Test Title",
            content="Test content",
            file_name="test.pdf",
            page_number=1,
            section_id="test_1",
            level=1,
        )
        assert section.title == "Test Title"
        assert section.content == "Test content"
        assert section.file_name == "test.pdf"
        assert section.page_number == 1
        assert section.section_id == "test_1"
        assert section.level == 1


class TestPyMuPDFDocumentProcessor:
    def setup_method(self):
        self.processor = PyMuPDFDocumentProcessor(chunk_size=500, min_section_size=10)

    def test_split_content_below_max(self):
        content = "Short content"
        chunks = self.processor._split_content(content, 1000)
        assert chunks == [content]

    def test_split_content_above_max(self):
        content = "\n\n".join(["Paragraph " + str(i) for i in range(20)])
        chunks = self.processor._split_content(content, 100)
        assert len(chunks) > 1
        assert all(len(c) <= 120 for c in chunks)

    def test_parse_markdown_sections(self):
        md = """# Introduction
This is the intro section with enough content to meet the minimum size.

# Methods
This is the methods section with enough content to be kept.

## Sub-method
This is a subsection with enough detail.

# Conclusion
Final section content."""

        sections = self.processor._parse_markdown_sections(md, "test.md", "test.md")
        assert len(sections) > 0
        assert any(s.title == "Introduction" for s in sections)
        assert any(s.title == "Methods" for s in sections)
        assert any(s.title == "Sub-method" for s in sections)
        assert all(s.file_name == "test.md" for s in sections)

    def test_parse_markdown_sections_heading_levels(self):
        md = """# H1 Title
Content for H1.

## H2 Title
Content for H2.

### H3 Title
Content for H3."""

        sections = self.processor._parse_markdown_sections(md, "test.md", "test.md")
        levels = {s.title: s.level for s in sections}
        assert levels.get("H1 Title") == 1
        assert levels.get("H2 Title") == 2
        assert levels.get("H3 Title") == 3

    def test_parse_markdown_file_not_found(self):
        import pytest

        with pytest.raises(FileNotFoundError):
            self.processor.extract_from_pdf("nonexistent.pdf")

    def test_extract_from_text(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("This is a plain text file with some content.")
            tmp_path = f.name

        try:
            sections = self.processor._extract_from_text(tmp_path)
            assert len(sections) == 1
            assert sections[0].content == "This is a plain text file with some content."
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_extract_from_markdown(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write("""# Chapter 1
Content for chapter one.

# Chapter 2
Content for chapter two.""")
            tmp_path = f.name

        try:
            sections = self.processor._extract_from_markdown(tmp_path)
            assert len(sections) == 2
            assert sections[0].title == "Chapter 1"
            assert sections[1].title == "Chapter 2"
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_chunk_sections(self):
        sections = [
            DocumentSection(
                title="Small Section",
                content="Small content",
                file_name="test.md",
                page_number=1,
                section_id="test_1",
                level=1,
            ),
            DocumentSection(
                title="Large Section",
                content="\n\n".join(["Paragraph " + str(i) for i in range(20)]),
                file_name="test.md",
                page_number=1,
                section_id="test_2",
                level=1,
            ),
        ]

        self.processor.chunk_size = 200
        chunked = self.processor.chunk_sections(sections)
        assert len(chunked) > 1
        for chunk in chunked:
            assert len(chunk["content"]) <= 220

    def test_section_to_dict(self):
        section = DocumentSection(
            title="Test", content="Content", file_name="f.md", page_number=2, section_id="f_1", level=2
        )
        d = self.processor._section_to_dict(section)
        assert d["title"] == "Test"
        assert d["content"] == "Content"
        assert d["file_name"] == "f.md"
        assert d["page_number"] == 2
        assert d["section_id"] == "f_1"
        assert d["level"] == 2

    def test_save_and_load_json(self):
        sections = [
            DocumentSection(title="T1", content="C1", file_name="f.md", page_number=1, section_id="f_1", level=1),
            DocumentSection(title="T2", content="C2", file_name="f.md", page_number=1, section_id="f_2", level=1),
        ]
        chunked = self.processor.chunk_sections(sections)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
            tmp_path = f.name

        try:
            self.processor.save_sections_to_json(chunked, tmp_path)
            loaded = self.processor.load_sections_from_json(tmp_path)
            assert len(loaded) == 2
            assert loaded[0]["title"] == "T1"
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def test_process_document_folder_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = self.processor.process_document_folder(tmpdir)
            assert result == []

    def test_process_document_folder_no_supported(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "notes.txt").write_text("Some text content for testing.", encoding="utf-8")
            result = self.processor.process_document_folder(tmpdir, supported_formats=(".pdf", ".md"))
            assert result == []

    def test_process_document_folder_with_txt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "notes.txt").write_text("Some text content for testing.", encoding="utf-8")
            result = self.processor.process_document_folder(tmpdir)
            assert len(result) > 0
