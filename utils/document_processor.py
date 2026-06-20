"""
Document processing module using PyMuPDF4LLM.
Extracts structured sections from PDFs for local-first Q&A.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf4llm


@dataclass
class DocumentSection:
    """Represents a structured section of a document."""

    title: str
    content: str
    file_name: str
    page_number: int
    section_id: str
    level: int = 1  # Heading level (1-6)


class PyMuPDFDocumentProcessor:
    """
    Document processor using PyMuPDF4LLM for extracting structured sections.
    Implements the Find-Retrieve-Answer workflow from Mozilla.ai blueprint.
    """

    def __init__(self, chunk_size: int = 1000, min_section_size: int = 100):
        """
        Initialize the document processor.

        Args:
            chunk_size: Maximum size of text chunks (characters)
            min_section_size: Minimum size for a section to be retained (characters)
        """
        self.chunk_size = chunk_size
        self.min_section_size = min_section_size
        self.sections: list[DocumentSection] = []

    def extract_from_pdf(self, pdf_path: str) -> list[DocumentSection]:
        """
        Extract structured sections from a PDF using PyMuPDF4LLM.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            List of DocumentSection objects

        Raises:
            FileNotFoundError: If PDF file doesn't exist
            Exception: If extraction fails
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        try:
            # Use pymupdf4llm to extract markdown with structure
            md_text = pymupdf4llm.to_markdown(pdf_path)

            file_name = Path(pdf_path).name
            sections = self._parse_markdown_sections(md_text, file_name, pdf_path)

            return sections

        except Exception as e:
            raise Exception(f"Error extracting PDF {pdf_path}: {e!s}") from e

    def extract_from_document(self, file_path: str) -> list[DocumentSection]:
        """
        Extract sections from various document formats.

        Args:
            file_path: Path to document file (PDF, TXT, MD)

        Returns:
            List of DocumentSection objects
        """
        ext = Path(file_path).suffix.lower()

        if ext == ".pdf":
            return self.extract_from_pdf(file_path)
        elif ext == ".txt":
            return self._extract_from_text(file_path)
        elif ext == ".md":
            return self._extract_from_markdown(file_path)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

    def _extract_from_text(self, file_path: str) -> list[DocumentSection]:
        """Extract sections from plain text file."""
        try:
            with open(file_path, encoding="utf-8") as f:
                content = f.read()

            file_name = Path(file_path).name

            # Create single section for text files
            section = DocumentSection(
                title=file_name,
                content=content,
                file_name=file_name,
                page_number=1,
                section_id=f"{file_name}_1",
                level=1,
            )

            return [section]

        except Exception as e:
            raise Exception(f"Error extracting text file {file_path}: {e!s}") from e

    def _extract_from_markdown(self, file_path: str) -> list[DocumentSection]:
        """Extract sections from markdown file with heading hierarchy."""
        try:
            with open(file_path, encoding="utf-8") as f:
                content = f.read()

            file_name = Path(file_path).name
            sections = self._parse_markdown_sections(content, file_name, file_path)

            return sections

        except Exception as e:
            raise Exception(f"Error extracting markdown file {file_path}: {e!s}") from e

    def _parse_markdown_sections(self, markdown_text: str, file_name: str, _source_path: str) -> list[DocumentSection]:
        """
        Parse markdown text into structured sections based on heading hierarchy.

        Args:
            markdown_text: Markdown formatted text
            file_name: Name of source file
            source_path: Path to source file for page extraction

        Returns:
            List of DocumentSection objects
        """
        sections = []
        lines = markdown_text.split("\n")

        current_section = None
        current_content: list[str] = []
        page_number = 1
        section_counter = 0

        for line in lines:
            # Detect heading levels (# to ######)
            if line.startswith("#"):
                # Save previous section if it has content
                if current_section is not None and current_content:
                    content = "\n".join(current_content).strip()
                    if len(content) >= self.min_section_size:
                        current_section.content = content
                        sections.append(current_section)

                # Parse heading level and title
                level = len(line) - len(line.lstrip("#"))
                title = line.lstrip("#").strip()

                section_counter += 1
                section_id = f"{file_name}_{section_counter}"

                current_section = DocumentSection(
                    title=title,
                    content="",
                    file_name=file_name,
                    page_number=page_number,
                    section_id=section_id,
                    level=level,
                )
                current_content = []

                # Track page breaks in markdown (if present)
                if "---" in line or "***" in line:
                    page_number += 1

            elif line.strip():  # Non-empty line
                current_content.append(line)

            elif not line.strip() and current_content and current_section is not None:
                # Preserve paragraph breaks
                current_content.append("")

        # Save final section
        if current_section is not None and current_content:
            content = "\n".join(current_content).strip()
            if len(content) >= self.min_section_size:
                current_section.content = content
                sections.append(current_section)

        return sections

    def chunk_sections(self, sections: list[DocumentSection]) -> list[dict[str, Any]]:
        """
        Chunk sections that exceed chunk_size while maintaining structure.

        Args:
            sections: List of DocumentSection objects

        Returns:
            List of chunked sections as dictionaries
        """
        chunked = []

        for section in sections:
            if len(section.content) <= self.chunk_size:
                chunked.append(self._section_to_dict(section))
            else:
                # Split into smaller chunks
                content_chunks = self._split_content(section.content, self.chunk_size)

                for i, chunk in enumerate(content_chunks):
                    chunk_section = DocumentSection(
                        title=section.title,
                        content=chunk,
                        file_name=section.file_name,
                        page_number=section.page_number,
                        section_id=f"{section.section_id}_chunk_{i}",
                        level=section.level,
                    )
                    chunked.append(self._section_to_dict(chunk_section))

        return chunked

    def _split_content(self, content: str, max_size: int) -> list[str]:
        """
        Split content into chunks while trying to break at paragraph boundaries.

        Args:
            content: Text content to split
            max_size: Maximum chunk size

        Returns:
            List of content chunks
        """
        if len(content) <= max_size:
            return [content]

        chunks = []
        paragraphs = content.split("\n\n")
        current_chunk: list[str] = []
        current_size = 0

        for paragraph in paragraphs:
            para_size = len(paragraph) + 2  # +2 for newlines

            if current_size + para_size > max_size and current_chunk:
                # Save current chunk
                chunks.append("\n\n".join(current_chunk))
                current_chunk = [paragraph]
                current_size = para_size
            else:
                current_chunk.append(paragraph)
                current_size += para_size

        if current_chunk:
            chunks.append("\n\n".join(current_chunk))

        return chunks

    def _section_to_dict(self, section: DocumentSection) -> dict[str, Any]:
        """Convert DocumentSection to dictionary format."""
        return {
            "title": section.title,
            "content": section.content,
            "file_name": section.file_name,
            "page_number": section.page_number,
            "section_id": section.section_id,
            "level": section.level,
        }

    def process_document_folder(
        self, folder_path: str, supported_formats: tuple[str, ...] = (".pdf", ".txt", ".md")
    ) -> list[dict[str, Any]]:
        """
        Process all documents in a folder.

        Args:
            folder_path: Path to folder containing documents
            supported_formats: Tuple of supported file extensions

        Returns:
            List of all chunked sections from all documents
        """
        all_sections = []

        if not os.path.exists(folder_path):
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        for file_name in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file_name)

            if not os.path.isfile(file_path):
                continue

            if not any(file_name.lower().endswith(fmt) for fmt in supported_formats):
                continue

            try:
                sections = self.extract_from_document(file_path)
                chunked = self.chunk_sections(sections)
                all_sections.extend(chunked)

                print(f"✓ Processed {file_name}: {len(chunked)} sections")

            except Exception as e:
                print(f"✗ Error processing {file_name}: {e!s}")

        return all_sections

    def save_sections_to_json(self, sections: list[dict[str, Any]], output_path: str) -> None:
        """
        Save processed sections to JSON file for persistence.

        Args:
            sections: List of section dictionaries
            output_path: Path to output JSON file
        """
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(sections, f, indent=2, ensure_ascii=False)

        print(f"✓ Saved {len(sections)} sections to {output_path}")

    def load_sections_from_json(self, json_path: str) -> list[dict[str, Any]]:
        """
        Load processed sections from JSON file.

        Args:
            json_path: Path to JSON file

        Returns:
            List of section dictionaries
        """
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"JSON file not found: {json_path}")

        with open(json_path, encoding="utf-8") as f:
            sections = json.load(f)

        print(f"✓ Loaded {len(sections)} sections from {json_path}")
        return sections

    def save_sections_as_files(self, sections: list[dict[str, Any]], output_dir: str) -> list[str]:
        """
        Save each section as an individual text file.
        Matches the Mozilla.ai blueprint approach for LLM-based section finding.

        Args:
            sections: List of section dicts from process_document_folder
            output_dir: Directory to save section files

        Returns:
            List of section names (file stems)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        for f in output_path.glob("*.txt"):
            f.unlink()

        section_names = []
        for i, section in enumerate(sections):
            title = section.get("title", f"section_{i}")
            safe_name = re.sub(r"[^\w\s-]", "", title).strip().replace(" ", "_")[:80]
            if not safe_name:
                safe_name = f"section_{i}"

            content = section.get("content", "")
            file_path = output_path / f"{safe_name}.txt"
            file_path.write_text(content, encoding="utf-8")
            section_names.append(safe_name)

        print(f"✓ Saved {len(sections)} section files to {output_dir}")
        return section_names
