"""Read a single file into Unstructured elements."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_unstructured import UnstructuredLoader
from langchain_community.document_loaders import UnstructuredMarkdownLoader


def load_pdf_elements(file_path: Path) -> list[Document]:
    loader = UnstructuredLoader(
        str(file_path),
        mode="elements",
        strategy="hi_res",
        extract_images_in_pdf=True,
        extract_image_block_types=["Image", "Table"],
    )
    return loader.load()


def load_md_elements(file_path: Path) -> list[Document]:
    # strategy / image options only apply to PDFs, so markdown gets a plain loader
    loader = UnstructuredMarkdownLoader(str(file_path), mode="elements")
    return loader.load()


def load_elements(file_path: Path) -> list[Document]:
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf_elements(file_path)
    if suffix == ".md":
        return load_md_elements(file_path)
    raise ValueError(f"Unsupported file type: {file_path}")