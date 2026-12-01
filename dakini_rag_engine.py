"""
Dakini RAG Engine: High-Performance Page-Aware Vector Search & Document Question Answering.
Directly interfaces with Qdrant Hybrid Storage and Cloudflare BGE-M3 / Google Gemini.
Guarantees precise 1-indexed page number tracking for every chunk and citation!
"""

import os
import sys
import re
import json
import time
import uuid
import argparse
from typing import List, Dict, Any, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STUDIO_DIR = os.path.join(BASE_DIR, "chunking_studio")
if STUDIO_DIR not in sys.path:
    sys.path.insert(0, STUDIO_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from dotenv import load_dotenv
load_dotenv()

from chunking_studio.src.document_parsers import parse_document_pages
from chunking_studio.src.chunkers import (
    detect_document_strategy,
    get_chunker,
    apply_contextual_chunk_grounding
)
from chunking_studio.src.chunkers.base import count_units, split_text_to_ceiling, ChunkResult
from src.cloudflare_config import ALL_CLOUDFLARE_MODELS, AVAILABLE_MODEL_IDS
from src.cloudflare_embedder import CloudflareEmbedder
from src.qdrant_manager import LocalQdrantManager
from src.rag_answerer import RAGAnswerEngine, LLM_MODELS

# Global singletons
_embedder = None
_qdrant_manager = None
_rag_answerer = None


def get_embedder() -> CloudflareEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = CloudflareEmbedder()
    return _embedder


def get_qdrant_manager() -> LocalQdrantManager:
    global _qdrant_manager
    if _qdrant_manager is None:
        _qdrant_manager = LocalQdrantManager()
    return _qdrant_manager



def set_instances(embedder_inst=None, qdrant_inst=None, answerer_inst=None):
    global _embedder, _qdrant_manager, _rag_answerer
    if embedder_inst is not None:
        _embedder = embedder_inst
    if qdrant_inst is not None:
        _qdrant_manager = qdrant_inst
    if answerer_inst is not None:
        _rag_answerer = answerer_inst

def get_rag_answerer() -> RAGAnswerEngine:
    global _rag_answerer
    if _rag_answerer is None:
        _rag_answerer = RAGAnswerEngine()
    return _rag_answerer


def index_document(
    file_path: Optional[str] = None,
    doc_id: Optional[str] = None,
    doc_name: Optional[str] = None,
    chunk_size: int = 512,
    overlap: int = 50,
    unit: str = "tokens",
    model_ids: Optional[List[str]] = None,
    clear_previous: bool = False,
    file_url: Optional[str] = None,
    file_bytes: Optional[bytes] = None
) -> Dict[str, Any]:
    """
    Parses a document (PDF, DOCX, PPTX, TXT) from Cloudflare R2 URL, raw bytes, or path,
    breaks it down into pages, chunks each page with 1-indexed page_number metadata,
    generates hybrid vector embeddings, and stores them in Qdrant.
    """
    filename = os.path.basename(doc_name or file_path or "document.pdf")
    clean_doc_name = (doc_name or filename).strip()
    clean_doc_id = (doc_id or clean_doc_name).strip()

    t0 = time.time()
    if file_bytes is not None:
        pages = parse_document_pages(file_bytes, filename)
    elif file_url:
        import urllib.request
        with urllib.request.urlopen(file_url, timeout=30) as resp:
            downloaded = resp.read()
        pages = parse_document_pages(downloaded, filename)
    else:
        if not file_path or not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        pages = parse_document_pages(file_path, filename)
    if not pages:
        raise ValueError(f"No text content could be extracted from: {filename}")

    # Chunk page-by-page to guarantee 100% page boundary integrity
    all_chunks: List[ChunkResult] = []
    chunk_counter = 1

    for p in pages:
        p_num = p.get("page_number", 1)
        p_text = (p.get("text") or "").strip()
        if not p_text:
            continue

        strategy, _ = detect_document_strategy(p_text)
        chunker = get_chunker(
            strategy,
            unit=unit,
            chunk_size=chunk_size,
            overlap=overlap,
            target_words=chunk_size,
            overlap_words=overlap
        )

        page_meta = {
            "doc_title": clean_doc_name,
            "page_number": p_num,
            "doc_id": clean_doc_id
        }

        raw_page_chunks = chunker.chunk(p_text, metadata=page_meta)

        # Apply grounding with page anchor
        page_anchor = f"[Page {p_num} | {clean_doc_name}]"
        for c in raw_page_chunks:
            c_text = (c.text or c.raw_text or "").strip()
            if not c_text:
                continue

            # Enforce ceiling per sub-chunk while keeping page_number
            if count_units(c_text, unit) > chunk_size:
                sub_parts = split_text_to_ceiling(c_text, chunk_size, unit)
                for s_idx, sp in enumerate(sub_parts, 1):
                    all_chunks.append(
                        ChunkResult(
                            chunk_id=chunk_counter,
                            start_char=c.start_char,
                            end_char=c.end_char,
                            text=sp,
                            raw_text=sp,
                            chunk_type=c.chunk_type,
                            context_grounding=page_anchor,
                            metadata={
                                **c.metadata,
                                "page_number": p_num,
                                "doc_name": clean_doc_name,
                                "sub_chunk": True,
                                "part": s_idx
                            }
                        )
                    )
                    chunk_counter += 1
            else:
                c.chunk_id = chunk_counter
                c.context_grounding = page_anchor
                c.metadata["page_number"] = p_num
                c.metadata["doc_name"] = clean_doc_name
                all_chunks.append(c)
                chunk_counter += 1

    if not all_chunks:
        raise ValueError(f"No chunks generated for {clean_doc_name}")

    embedder = get_embedder()
    qdrant = get_qdrant_manager()

    chosen_models = model_ids or ["@cf/baai/bge-m3"]
    chunk_dicts = [c.to_dict() for c in all_chunks]
    chunk_texts = [c.text for c in all_chunks]

    if clear_previous:
        qdrant.delete_document(clean_doc_id)

    # Embed and upsert
    embeddings_by_model = {}
    latencies = {}
    for mid in chosen_models:
        vectors, lat_ms = embedder.embed_texts(chunk_texts, model_id=mid)
        embeddings_by_model[mid] = vectors
        latencies[mid] = round(lat_ms, 2)

    upsert_res = qdrant.upsert_document_chunks(
        doc_id=clean_doc_id,
        doc_name=clean_doc_name,
        chunks=chunk_dicts,
        embeddings_by_model=embeddings_by_model
    )

    elapsed_ms = round((time.time() - t0) * 1000, 1)

    return {
        "status": "success",
        "doc_id": clean_doc_id,
        "doc_name": clean_doc_name,
        "page_count": len(pages),
        "chunk_count": len(all_chunks),
        "models": list(embeddings_by_model.keys()),
        "indexing_time_ms": elapsed_ms,
        "upsert_results": upsert_res
    }



def search_rag(
    query: str,
    doc_ids: Optional[List[str]] = None,
    top_k: int = 4,
    model_id: str = "@cf/baai/bge-m3"
) -> Dict[str, Any]:
    clean_query = (query or "").strip()
    if not clean_query:
        return {"status": "error", "error": "Query cannot be empty", "relevant_page": 1, "pages_tour": [1], "hits": []}

    embedder = get_embedder()
    qdrant = get_qdrant_manager()

    q_vec, api_lat = embedder.embed_single_query(clean_query, model_id=model_id)
    hits, qdrant_lat = qdrant.search(
        query_vector=q_vec,
        model_id=model_id,
        doc_ids=doc_ids,
        top_k=top_k,
        raw_query=clean_query
    )
    # Strictly isolate search to requested doc_ids - never fall back to doc_ids=None as it leaks unrelated documents!

    first_page = 1
    if hits:
        first_page = hits[0].get("page_number", 1)

    pages_tour = []
    for h in (hits or []):
        p = h.get("page_number", 1)
        if p and p not in pages_tour:
            pages_tour.append(p)

    return {
        "status": "success",
        "relevant_page": int(first_page),
        "pages_tour": pages_tour or [1],
        "hits": hits or []
    }


def query_rag(
    query: str,
    doc_ids: Optional[List[str]] = None,
    top_k: int = 4,
    model_id: str = "@cf/baai/bge-m3",
    llm_model: str = "gemini-3-flash-preview"
) -> Dict[str, Any]:
    """
    Executes hybrid dense+sparse vector search in Qdrant, retrieves the top
    grounded chunks (with their exact page numbers), and synthesizes a direct
    grounded answer with citations.
    """
    clean_query = (query or "").strip()
    if not clean_query:
        return {"status": "error", "error": "Query cannot be empty"}

    embedder = get_embedder()
    qdrant = get_qdrant_manager()
    answerer = get_rag_answerer()

    t0 = time.time()

    # 1. Embed query
    q_vec, api_lat = embedder.embed_single_query(clean_query, model_id=model_id)

    # 2. Search Qdrant
    hits, qdrant_lat = qdrant.search(
        query_vector=q_vec,
        model_id=model_id,
        doc_ids=doc_ids,
        top_k=top_k,
        raw_query=clean_query
    )

    if not hits:
        # Check without doc_id filter if filter was specified
        if doc_ids:
            hits, qdrant_lat = qdrant.search(
                query_vector=q_vec,
                model_id=model_id,
                doc_ids=None,
                top_k=top_k,
                raw_query=clean_query
            )

    # 3. Grounded answer synthesis (synthesize answer even if hits is empty so conceptual & out-of-document queries succeed)
    ai_res = answerer.answer_question(
        query=clean_query,
        chunks=hits or [],
        model_id=llm_model
    )

    answer_text = ai_res.get("answer") or ""
    citations = ai_res.get("citations") or []

    # 4. Determine relevant pages and build progressive multi-page tour
    pages_tour = []
    for m in re.finditer(r"Page\s*(\d+)", answer_text, re.IGNORECASE):
        p_val = int(m.group(1))
        if p_val not in pages_tour:
            pages_tour.append(p_val)
    for c in citations:
        p_val = c.get("page_number")
        if p_val and p_val not in pages_tour:
            pages_tour.append(p_val)

    lower_ans = (answer_text or "").lower()
    is_absent = (
        "do not contain" in lower_ans
        or "does not contain" in lower_ans
        or "not appear in the provided" in lower_ans
        or "not appear in the document" in lower_ans
        or "not found in the document" in lower_ans
        or "outside the scope" in lower_ans
        or "irrelevant to" in lower_ans
        or "does not specify" in lower_ans
        or "no relevant" in lower_ans
    )

    is_out_of_doc = is_absent or (len(hits or []) == 0)
    if is_out_of_doc:
        citations = []
        pages_tour = []
        relevant_page = 1
    else:
        relevant_page = pages_tour[0] if pages_tour else 1

    total_latency = round((time.time() - t0) * 1000, 1)

    return {
        "status": "success",
        "query": clean_query,
        "answer": answer_text,
        "relevant_page": int(relevant_page) if not is_out_of_doc else None,
        "pages_tour": pages_tour if not is_out_of_doc else [],
        "target_button": f"Page {relevant_page}" if not is_out_of_doc else None,
        "target_button_id": f"btn_page_{relevant_page}" if not is_out_of_doc else None,
        "citations": citations if not is_out_of_doc else [],
        "is_out_of_document": is_out_of_doc,
        "top_chunks": [] if is_out_of_doc else [
            {
                "chunk_id": h.get("chunk_id"),
                "page_number": h.get("page_number", 1),
                "score": h.get("score", 0.0),
                "doc_name": h.get("doc_name") or h.get("metadata", {}).get("doc_title", "")
            }
            for h in (hits or [])
        ],
        "latency_ms": total_latency,
        "retrieval_ms": round(api_lat + qdrant_lat, 1),
        "llm_model": llm_model
    }


def main():
    parser = argparse.ArgumentParser(description="Dakini RAG Engine CLI")
    parser.add_argument("--index", type=str, help="Path to document file to index")
    parser.add_argument("--doc-id", type=str, help="Optional document ID", default=None)
    parser.add_argument("--doc-name", type=str, help="Optional document display name", default=None)
    parser.add_argument("--query", type=str, help="User question to answer using RAG")
    parser.add_argument("--model", type=str, help="Embedding model ID", default="@cf/baai/bge-m3")
    parser.add_argument("--llm", type=str, help="LLM model for answer synthesis", default="gemini-3-flash-preview")
    parser.add_argument("--list", action="store_true", help="List all indexed documents")

    args = parser.parse_args()

    if args.list:
        qm = get_qdrant_manager()
        docs = qm.list_documents()
        print(json.dumps({"documents": docs, "stats": qm.get_collection_stats()}, indent=2))
        return

    if args.index:
        res = index_document(
            file_path=args.index,
            doc_id=args.doc_id,
            doc_name=args.doc_name,
            model_ids=[args.model]
        )
        print(json.dumps(res, indent=2))
        return

    if args.query:
        doc_ids = [args.doc_id] if args.doc_id else None
        res = query_rag(
            query=args.query,
            doc_ids=doc_ids,
            model_id=args.model,
            llm_model=args.llm
        )
        print(json.dumps(res, indent=2))
        return

    parser.print_help()


if __name__ == "__main__":
    main()
