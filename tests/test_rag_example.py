"""Exercise the RAG example with the optional Chroma integration."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

from langstruct.core.schemas import ExtractionResult


def test_rag_preserves_scalar_metadata_and_applies_all_filters(monkeypatch):
    pytest.importorskip("langchain_chroma")
    from langchain_core.embeddings import DeterministicFakeEmbedding

    example = Path(__file__).resolve().parents[1] / "examples/06_rag_integration.py"
    rag_class = runpy.run_path(str(example))["EnhancedRAGSystem"]
    functions = rag_class.__init__.__globals__

    def extract(text):
        region, revenue = text.split()
        return ExtractionResult(
            entities={
                "region": region,
                "revenue": int(revenue),
                "details": {"nested": 1},
            },
            sources={},
            confidence=0.9,
            metadata={},
        )

    monkeypatch.setitem(
        functions, "LangStruct", lambda **_: SimpleNamespace(extract=extract)
    )
    monkeypatch.setitem(
        functions, "OpenAIEmbeddings", lambda: DeterministicFakeEmbedding(size=8)
    )
    rag = rag_class({"region": "west", "revenue": 70})
    try:
        rag.process_documents(["west 70", "west 35", "west 110", "east 70"])
        assert len(rag.query("revenue", k=4).documents) == 4
        assert len(rag.query("revenue", {"region": ["west"]}, k=4).documents) == 3
        result = rag.query(
            "revenue", {"region": "west", "revenue": {"$gte": 50, "$lt": 100}}
        )
        assert [doc.page_content for doc in result.documents] == ["west 70"]
        assert result.documents[0].metadata == {
            "region": "west",
            "revenue": 70,
            "doc_id": 0,
            "chunk_id": 0,
            "langstruct_confidence": 0.9,
        }
    finally:
        if rag.vectorstore is not None:
            rag.vectorstore.delete_collection()
