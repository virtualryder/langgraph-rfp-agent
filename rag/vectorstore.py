"""
ChromaDB vector store setup and knowledge base ingestion.

Knowledge base categories:
  - past_proposals: Prior winning proposals (anonymized)
  - boilerplate: Standard section text (capabilities, past performance)
  - pricing_notes: Pricing guidance and cost structures
  - org_capabilities: Team bios, certifications, NAICS codes
  - compliance_templates: Standard compliance statements
"""

import os
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document

from utils.document_parser import extract_text_from_file, chunk_text, clean_text


CHROMA_PERSIST_DIR = Path(__file__).parent.parent / "data" / "chroma_db"
KNOWLEDGE_BASE_DIR = Path(__file__).parent.parent / "data" / "knowledge_base"
COLLECTION_NAME = "rfp_knowledge_base"


def get_vectorstore(embeddings: Optional[OpenAIEmbeddings] = None) -> Chroma:
    """
    Load or create the ChromaDB vector store.

    Returns a LangChain Chroma instance ready for similarity search.
    """
    if embeddings is None:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_PERSIST_DIR),
    )


def ingest_knowledge_base(
    knowledge_base_dir: Optional[Path] = None,
    embeddings: Optional[OpenAIEmbeddings] = None,
    force_reingest: bool = False,
) -> Chroma:
    """
    Ingest all documents from the knowledge base directory into ChromaDB.

    Directory structure expected:
      knowledge_base/
        past_proposals/     → category: "past_proposal"
        boilerplate/        → category: "boilerplate"
        pricing_notes/      → category: "pricing"
        org_capabilities/   → category: "capability"
        compliance/         → category: "compliance"

    Args:
        knowledge_base_dir: Override default knowledge base path
        embeddings: OpenAI embeddings instance
        force_reingest: Delete and re-ingest even if collection exists

    Returns:
        Chroma vectorstore instance
    """
    kb_dir = knowledge_base_dir or KNOWLEDGE_BASE_DIR
    if embeddings is None:
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    vectorstore = get_vectorstore(embeddings)

    # Check if already ingested
    if not force_reingest:
        try:
            count = vectorstore._collection.count()
            if count > 0:
                print(f"Knowledge base already loaded: {count} chunks in ChromaDB.")
                return vectorstore
        except Exception:
            pass

    print("Ingesting knowledge base into ChromaDB...")
    documents = []

    category_dirs = {
        "past_proposals": "past_proposal",
        "boilerplate": "boilerplate",
        "pricing_notes": "pricing",
        "org_capabilities": "capability",
        "compliance": "compliance",
    }

    for subdir, category in category_dirs.items():
        subdir_path = kb_dir / subdir
        if not subdir_path.exists():
            continue

        for file_path in subdir_path.iterdir():
            if file_path.suffix.lower() not in (".txt", ".pdf", ".docx", ".md"):
                continue

            try:
                raw_text = extract_text_from_file(file_path)
                clean = clean_text(raw_text)
                chunks = chunk_text(clean, chunk_size=800, overlap=100)

                for chunk in chunks:
                    documents.append(Document(
                        page_content=chunk["text"],
                        metadata={
                            "source": file_path.name,
                            "category": category,
                            "chunk_index": chunk["chunk_index"],
                            "file_path": str(file_path),
                        }
                    ))
                print(f"  Ingested {file_path.name}: {len(chunks)} chunks")

            except Exception as e:
                print(f"  WARNING: Could not ingest {file_path.name}: {e}")

    if documents:
        vectorstore.add_documents(documents)
        print(f"Total chunks ingested: {len(documents)}")
    else:
        print("WARNING: No documents found in knowledge base directory.")

    return vectorstore


def add_rfp_to_store(rfp_text: str, rfp_filename: str, vectorstore: Chroma) -> None:
    """Add an uploaded RFP to the vector store for cross-reference."""
    clean = clean_text(rfp_text)
    chunks = chunk_text(clean, chunk_size=600, overlap=100)
    documents = [
        Document(
            page_content=chunk["text"],
            metadata={
                "source": rfp_filename,
                "category": "rfp_upload",
                "chunk_index": chunk["chunk_index"],
            }
        )
        for chunk in chunks
    ]
    vectorstore.add_documents(documents)
