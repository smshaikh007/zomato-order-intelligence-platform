"""Part D: (re)build the persisted Chroma collection of help-centre policies with one command.

Run:  PYTHONPATH=. python scripts/partD_build_index.py
chroma_store/ is git-ignored; this script recreates it from data/help_center.json.
"""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app import retrieval


def index_facts() -> dict:
    """Build the index and collect the numbers the report quotes."""
    stats = retrieval.build_index()
    docs = retrieval.load_docs()
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=0)
    chunks_text = sum(len(splitter.split_text(d["text"])) for d in docs)
    chunks_indexed = sum(len(splitter.split_text(d["indexed"])) for d in docs)
    assert chunks_text == chunks_indexed == len(docs), "a document was split into several chunks"
    r = retrieval.Retriever()
    filtered = r.dense("How do I get my money back for a cancelled order?", k=3, where={"category": "RF"})
    return {
        **stats,
        "n_docs": len(docs),
        "max_len_text": max(len(d["text"]) for d in docs),
        "max_len_indexed": max(len(d["indexed"]) for d in docs),
        "chunks_text": chunks_text, "chunks_indexed": chunks_indexed,
        "filtered_query": "How do I get my money back for a cancelled order?",
        "filtered_hits": [(doc_id, round(sim, 4), r.text[doc_id]) for doc_id, sim in filtered],
    }


def main() -> None:
    facts = index_facts()
    print(f"[D] collection '{retrieval.COLLECTION}' count = {facts['count']} | dim = {facts['dim']} | "
          f"max |norm-1| = {facts['max_norm_error']:.2e}")
    print(f"[D] longest policy text = {facts['max_len_text']} chars, longest indexed string = {facts['max_len_indexed']} chars; "
          f"chunks at size 300: {facts['chunks_text']} / {facts['chunks_indexed']} (one per document)")
    print(f"[D] metadata-filtered query (category = RF): {facts['filtered_query']}")
    for doc_id, sim, _ in facts["filtered_hits"]:
        print(f"      {doc_id}  similarity={sim}")


if __name__ == "__main__":
    main()
