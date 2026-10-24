"""
Embedding + vector storage for the Terms & Privacy Decoder.

run from the repo root:
    python -m src.ingestion.indexer

WHAT THIS FILE DOES (overview):
    PART 1 - Imports & settings : tools we use and where the database lives.
    PART 2 - get_embeddings()   : creates the embedding model (text -> vector).
    PART 3 - get_vectorstore()  : opens the Chroma database (also used later
                                  by the retriever).
    PART 4 - build_index()      : loads + chunks the documents, embeds every
                                  chunk and saves it into Chroma.
    PART 5 - main block         : builds the index and runs one test search.
"""

# ---------------------------------------------------------------------------
# PART 1: IMPORTS & SETTINGS
# ---------------------------------------------------------------------------
# shutil = lets us delete a whole folder (used to wipe the old database).
import shutil

# Path = a safe, cross-platform way to work with file paths.
from pathlib import Path

# Chroma = the vector database (stores vectors + text + metadata).
from langchain_chroma import Chroma

# HuggingFaceEmbeddings = LangChain wrapper around SentenceTransformers models.
from langchain_huggingface import HuggingFaceEmbeddings

# Reuse the functions we already wrote in the ingestion step.
from src.ingestion.loader import load_documents, chunk_documents

# Folder where Chroma saves its files on disk (so we index once, reuse later).
CHROMA_DIR = Path("data/chroma")

# Name of the collection inside Chroma (like a table name in a normal database).
COLLECTION = "policies"

# The embedding model: turns each text into a 384-number vector.
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# PART 2: EMBEDDING MODEL
# Input : nothing.   Output: an embedding model object.
# ---------------------------------------------------------------------------
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the embedding model. Indexing and querying MUST use the same one."""
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,  # downloads the model on the first run only
        # normalize = make every vector length 1, which cosine similarity needs.
        encode_kwargs={"normalize_embeddings": True},
    )


# ---------------------------------------------------------------------------
# PART 3: OPEN THE DATABASE
# Input : nothing.   Output: a Chroma object connected to data/chroma.
# The retriever in the next step will import and call this function.
# ---------------------------------------------------------------------------
def get_vectorstore() -> Chroma:
    """Open (or create) the Chroma database on disk."""
    return Chroma(
        collection_name=COLLECTION,              # which collection to use
        embedding_function=get_embeddings(),     # Chroma uses this to embed text
        persist_directory=str(CHROMA_DIR),       # where to save the data on disk
        # compare vectors by cosine similarity (matches the normalized vectors).
        collection_metadata={"hnsw:space": "cosine"},
    )


# ---------------------------------------------------------------------------
# PART 4: BUILD THE INDEX
# Input : rebuild flag.   Output: the filled Chroma database.
# Steps : load files -> chunk -> embed -> store (embedding + storing happen
#         together inside add_documents).
# ---------------------------------------------------------------------------
def build_index(rebuild: bool = True) -> Chroma:
    """Load, chunk, embed and store all documents."""

    # Delete the old database first, otherwise re-running adds duplicate chunks.
    if rebuild and CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)

    # Steps 1 + 2: read the raw files, then cut them into small chunks.
    chunks = chunk_documents(load_documents())

    # Open the (now empty) database.
    store = get_vectorstore()

    # Steps 3 + 4: add chunks in batches of 500 because Chroma limits how many
    # can be inserted at once. Each chunk is embedded, then saved with its
    # text and metadata.
    batch = 500
    for i in range(0, len(chunks), batch):
        store.add_documents(chunks[i : i + batch])
        print(f"Indexed {min(i + batch, len(chunks))}/{len(chunks)}")
    return store


# ---------------------------------------------------------------------------
# PART 5: MAIN BLOCK
# Runs only when you execute this file directly, not when it is imported.
# Used as a quick sanity check that the index works.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    store = build_index()

    # Test question to see if semantic search returns sensible chunks.
    query = "Can Instagram retain my data after account deletion?"

    # Get the 3 closest chunks. score = distance (LOWER = more similar).
    for doc, score in store.similarity_search_with_score(query, k=3):
        print(f"\n[{score:.3f}] {doc.metadata['app']} | {doc.metadata['doc_type']}")
        print(doc.page_content[:1000])  # first 1000 characters of the chunk
