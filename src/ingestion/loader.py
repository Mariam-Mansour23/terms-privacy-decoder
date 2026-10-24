"""
Ingestion for the Terms & Privacy Decoder.

run from the repo root:
    python -m src.ingestion.loader

WHAT THIS FILE DOES (overview):
    PART 1 - Imports & settings : tools we use and where the data lives.
    PART 2 - load_documents()   : reads every .md/.txt file from data/raw and
                                  attaches metadata (app, doc_type, source_file).
    PART 3 - chunk_documents()  : cuts each long document into small chunks
                                  (first by headers, then by size).
    PART 4 - main block         : runs both functions and prints a summary so
                                  we can check that ingestion worked.

Expected raw layout:
    data/raw/<App>/<App>_pp.md   (privacy policy)
    data/raw/<App>/<App>_ts.md   (terms of service)
"""

# ---------------------------------------------------------------------------
# PART 1: IMPORTS & SETTINGS
# ---------------------------------------------------------------------------
# Path = a safe, cross-platform way to work with file paths (Windows / Mac).
from pathlib import Path

# Document = LangChain's container: text (page_content) + info about it (metadata).
from langchain_core.documents import Document

# Two splitters from LangChain (the ingestion/chunking step):
#   MarkdownHeaderTextSplitter      -> cuts text at markdown headers (#, ##, ###)
#   RecursiveCharacterTextSplitter  -> cuts text into pieces of a fixed size
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

# Folder where the downloaded policies live (relative to the repo root).
RAW_DIR = Path("data/raw")

# ---------------------------------------------------------------------------
# PART 2: LOADING DOCUMENTS
# Input : the raw folder.   Output: a list of Document objects (1 per file).
# ---------------------------------------------------------------------------
def load_documents(raw_dir: Path = RAW_DIR) -> list[Document]:
    """Walk raw_dir and return one Document per file, with metadata."""
    docs = []  # we will fill this list and return it at the end

    # rglob("*.md") = look inside raw_dir AND all its sub-folders, for every .md file.
    for path in raw_dir.rglob("*.md"):

        # Read the whole file as text.
        # errors="ignore" = don't crash if a weird character appears.
        # .strip() = remove empty space at the start and end.
        text = path.read_text(encoding="utf-8", errors="ignore").strip()

        # Build one Document: the text + its "ID card" (metadata).
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "app": path.parent.name,   # folder name, e.g. "Amazon"
                    "doc_type": path.stem,     # file name without .md, e.g. "Amazon_pp"
                    "source_file": str(path.relative_to(raw_dir)),  
                },
            )
        )
    return docs


# ---------------------------------------------------------------------------
# PART 3: CHUNKING
# Input : the list of Documents.   Output: a longer list of small Documents.
# Why chunk? Embedding and retrieval work best on small, focused pieces,
# not on a whole 20-page policy.
# ---------------------------------------------------------------------------
def chunk_documents(
    docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 100
) -> list[Document]:
    """Two-stage split: by markdown headers, then by size."""

    # Stage 1 splitter: cuts at headers so each piece is one meaningful section.
    # strip_headers=False keeps the header text inside the chunk.
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
        strip_headers=False,
    )

    # Stage 2 splitter: if a section is still too long, cut it into pieces of
    # about chunk_size characters. chunk_overlap = the last ~100 characters of
    # one chunk are repeated at the start of the next, so a sentence cut in the
    # middle doesn't lose its context.
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    chunks = []  # all final chunks from all documents
    for doc in docs:
        # Stage 1: split this document into sections by headers.
        sections = header_splitter.split_text(doc.page_content)

        for section in sections:
            # The header splitter forgets our metadata, so put it back:
            # keep app / doc_type / source_file and add the header labels (h1...).
            section.metadata.update(doc.metadata)

        # Stage 2: split long sections by size and collect everything.
        chunks.extend(size_splitter.split_documents(sections))
    return chunks


# ---------------------------------------------------------------------------
# PART 4: MAIN BLOCK
# Runs only when you execute this file directly (python -m src.ingestion.loader),
# not when another file imports it. Used as a quick sanity check.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    documents = load_documents()
    print(f"Loaded {len(documents)} documents")          # expect: 2 per app
    print()

    # Set of unique app names, sorted alphabetically.
    apps = sorted({d.metadata["app"] for d in documents})
    print(f"Apps ({len(apps)}): {apps}")

    chunks = chunk_documents(documents)
    print(f"Created {len(chunks)} chunks")               # total small pieces


    # Show the first chunk so we can visually confirm the metadata and text.
    if chunks:
        print("\nSample chunk metadata:", chunks[0].metadata)
        print("Sample chunk text:", chunks[0].page_content[:300]) #first 300 chars