# Memory App

Semantic memory with ChromaDB vector search + Django ORM metadata.

## Key Files
- chromadb_backend.py — ChromaDB wrapper (lazy-loaded, singleton)
- chunker.py — Text chunking (markdown/code/generic)
- indexer.py — Directory indexing pipeline
- search.py — Semantic search interface
- writer.py — Memory entry creator (file + DB + ChromaDB + git)

## Models
- Collection — named group of memories
- Memory — single entry (title, category, content, source_file)
- Chunk — text chunk with chromadb_id linking to vector store

## How It Works
Django ORM stores metadata. ChromaDB stores embeddings. The chromadb_id
field on Chunk links the two. search_memories() queries ChromaDB for
similarity, then enriches results with Django ORM data.
