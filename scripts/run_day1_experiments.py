"""Reproducible Day 1 benchmark experiments for RESEARCH.md.

Compares:
1. Chunking strategies (Fixed-size vs. Pure Section vs. Section-aware overlapping).
2. Retrieval approaches (TF-IDF Keyword vs. Sentence-Transformer + FAISS Semantic vs. Hybrid).
3. Relevance threshold tuning to prevent out-of-scope / hallucinated matches.
4. End-to-end accuracy of `assistant.answer()` on the 28-question evaluation set.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assistant.chunker import chunk_by_fixed_size, chunk_by_section, chunk_sections
from assistant.document_loader import extract_structured_sections, load_document
from assistant.embeddings import DEFAULT_EMBEDDING_MODEL, embed_query, generate_embeddings
from assistant.qa import answer
from assistant.retriever import (
    DEFAULT_SCORE_THRESHOLD,
    HandbookRetriever,
    build_retrieval_index,
    retrieve,
)
from assistant.tfidf_retriever import build_tfidf_index, search_tfidf
from assistant.vector_store import create_vector_store, search_vector_store


def simple(text: str) -> str:
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


def extract_section_num(section_str: str | None) -> str | None:
    if not section_str:
        return None
    m = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(section_str))
    return m.group(1) if m else None


def evaluate_chunking(eval_items: list[dict], handbook_path: Path) -> list[dict]:
    """Compare Fixed-size, Pure Section, and Section-aware overlapping chunking."""
    raw_text = handbook_path.read_text(encoding="utf-8")
    pages = load_document(handbook_path)
    sections = extract_structured_sections(pages, filename=handbook_path.name)

    configs = [
        ("Fixed-size (120w, 30 overlap)", chunk_by_fixed_size(raw_text, 120, 30, handbook_path.name)),
        ("By section heading (no split)", chunk_by_section(sections, include_superseded=True)),
        ("Section-aware + overlap (180w, 40w)", chunk_sections(sections, 180, 40, include_superseded=True)),
    ]

    covered = [item for item in eval_items if item["section"] is not None]
    results_summary = []

    for label, chunks in configs:
        t0 = time.perf_counter()
        embs = generate_embeddings([c.text for c in chunks], model_name=DEFAULT_EMBEDDING_MODEL)
        store = create_vector_store(chunks, embs, model_name=DEFAULT_EMBEDDING_MODEL)
        build_ms = (time.perf_counter() - t0) * 1000.0

        top1_fact_hits = 0
        top3_fact_hits = 0
        top1_sec_hits = 0
        latencies = []

        for item in covered:
            qt0 = time.perf_counter()
            q_vec = embed_query(item["question"], model_name=DEFAULT_EMBEDDING_MODEL)
            hits = search_vector_store(store, q_vec, top_k=3, score_threshold=None, exclude_superseded=True)
            latencies.append((time.perf_counter() - qt0) * 1000.0)

            if hits:
                top1_sec = extract_section_num(hits[0].metadata.get("section"))
                if top1_sec == item["section"]:
                    top1_sec_hits += 1
                if all(re.search(rf"\b{re.escape(f)}\b", simple(hits[0].text)) for f in item["must_include"]):
                    top1_fact_hits += 1
                combined_top3 = " ".join(simple(h.text) for h in hits)
                if all(re.search(rf"\b{re.escape(f)}\b", combined_top3) for f in item["must_include"]):
                    top3_fact_hits += 1

        word_counts = [c.metadata["word_count"] for c in chunks]
        results_summary.append({
            "strategy": label,
            "num_chunks": len(chunks),
            "avg_words": round(sum(word_counts) / len(word_counts), 1),
            "max_words": max(word_counts),
            "build_ms": round(build_ms, 1),
            "avg_query_ms": round(sum(latencies) / len(latencies), 2),
            "top1_section_acc": f"{top1_sec_hits}/{len(covered)}",
            "top1_fact_hit": f"{top1_fact_hits}/{len(covered)}",
            "top3_fact_hit": f"{top3_fact_hits}/{len(covered)}",
        })
    return results_summary


def evaluate_retrieval_methods(eval_items: list[dict], handbook_path: Path) -> dict:
    """Compare TF-IDF, Semantic (SentenceTransformer+FAISS), and Hybrid retrieval."""
    pages = load_document(handbook_path)
    sections = extract_structured_sections(pages, filename=handbook_path.name)
    chunks = chunk_sections(sections, max_words=180, overlap_words=40, include_superseded=True)

    # 1. Build TF-IDF index
    t0 = time.perf_counter()
    tfidf_idx = build_tfidf_index(chunks)
    tfidf_build_ms = (time.perf_counter() - t0) * 1000.0
    tfidf_mem_kb = (
        tfidf_idx.matrix.data.nbytes
        + tfidf_idx.matrix.indices.nbytes
        + tfidf_idx.matrix.indptr.nbytes
    ) / 1024.0

    # 2. Build FAISS semantic index
    t0 = time.perf_counter()
    embs = generate_embeddings([c.text for c in chunks], model_name=DEFAULT_EMBEDDING_MODEL)
    faiss_store = create_vector_store(chunks, embs, model_name=DEFAULT_EMBEDDING_MODEL)
    semantic_build_ms = (time.perf_counter() - t0) * 1000.0
    semantic_mem_kb = embs.nbytes / 1024.0

    retriever = HandbookRetriever(
        vector_store=faiss_store,
        chunks=chunks,
        model_name=DEFAULT_EMBEDDING_MODEL,
        source_path=str(handbook_path),
        tfidf_index=tfidf_idx,
    )

    covered = [q for q in eval_items if q["section"] is not None]
    paraphrased = [q for q in eval_items if q["category"] == "paraphrased"]
    uncovered = [q for q in eval_items if q["section"] is None]

    def run_eval(mode: str, threshold: float) -> dict:
        top1_sec = 0
        top3_sec = 0
        para_top1 = 0
        covered_refused = 0
        uncovered_refused = 0
        latencies = []

        for item in eval_items:
            qt0 = time.perf_counter()
            if mode == "tfidf":
                hits = search_tfidf(tfidf_idx, item["question"], top_k=3, score_threshold=threshold, exclude_superseded=True)
            elif mode == "semantic":
                hits = retrieve(item["question"], retriever, top_k=3, score_threshold=threshold, exclude_superseded=True, hybrid_alpha=None)
            else:  # hybrid
                hits = retrieve(item["question"], retriever, top_k=3, score_threshold=threshold, exclude_superseded=True, hybrid_alpha=0.75)
            latencies.append((time.perf_counter() - qt0) * 1000.0)

            if item["section"] is None:
                if not hits:
                    uncovered_refused += 1
            else:
                if not hits:
                    covered_refused += 1
                else:
                    sec_nums = [extract_section_num(h.metadata.get("section")) for h in hits]
                    if sec_nums[0] == item["section"]:
                        top1_sec += 1
                        if item["category"] == "paraphrased":
                            para_top1 += 1
                    if item["section"] in sec_nums:
                        top3_sec += 1

        return {
            "mode": mode,
            "threshold": threshold,
            "avg_query_ms": round(sum(latencies) / len(latencies), 2),
            "top1_section": f"{top1_sec}/{len(covered)} ({100*top1_sec/len(covered):.1f}%)",
            "top3_recall": f"{top3_sec}/{len(covered)} ({100*top3_sec/len(covered):.1f}%)",
            "paraphrased_top1": f"{para_top1}/{len(paraphrased)} ({100*para_top1/len(paraphrased):.1f}%)",
            "covered_false_refusal": f"{covered_refused}/{len(covered)}",
            "uncovered_rejected": f"{uncovered_refused}/{len(uncovered)} ({100*uncovered_refused/len(uncovered):.1f}%)",
        }

    tfidf_sweep = [run_eval("tfidf", t) for t in (0.05, 0.08, 0.12, 0.16)]
    semantic_sweep = [run_eval("semantic", t) for t in (0.25, 0.30, 0.34, 0.38, 0.42)]
    hybrid_sweep = [run_eval("hybrid", t) for t in (0.25, 0.30, 0.34, 0.38, 0.42)]

    # Score margin analysis for semantic retrieval
    cov_scores, uncov_scores = [], []
    for item in eval_items:
        hits = retrieve(item["question"], retriever, top_k=1, score_threshold=0.0, exclude_superseded=True)
        score = hits[0].score if hits else 0.0
        if item["section"] is None:
            uncov_scores.append((item["id"], round(score, 4), item["question"]))
        else:
            cov_scores.append((item["id"], round(score, 4), item["question"]))

    return {
        "index_stats": {
            "num_chunks": len(chunks),
            "tfidf_build_ms": round(tfidf_build_ms, 2),
            "tfidf_mem_kb": round(tfidf_mem_kb, 2),
            "semantic_build_ms": round(semantic_build_ms, 2),
            "semantic_mem_kb": round(semantic_mem_kb, 2),
        },
        "tfidf_sweep": tfidf_sweep,
        "semantic_sweep": semantic_sweep,
        "hybrid_sweep": hybrid_sweep,
        "covered_min_score": min(s for _, s, _ in cov_scores),
        "covered_mean_score": round(sum(s for _, s, _ in cov_scores) / len(cov_scores), 4),
        "uncovered_max_score": max(s for _, s, _ in uncov_scores),
        "uncovered_mean_score": round(sum(s for _, s, _ in uncov_scores) / len(uncov_scores), 4),
        "lowest_covered": sorted(cov_scores, key=lambda x: x[1])[:5],
        "highest_uncovered": sorted(uncov_scores, key=lambda x: x[1], reverse=True),
    }


def evaluate_end_to_end_qa(eval_items: list[dict]) -> dict:
    """Measure actual `assistant.qa.answer()` performance on the 28-question set."""
    right_fact = 0
    right_section = 0
    not_covered_correct = 0
    covered_false_refusal = 0
    wrong_items = []

    covered_total = sum(1 for x in eval_items if x["section"] is not None)
    uncovered_total = sum(1 for x in eval_items if x["section"] is None)

    for item in eval_items:
        res = answer(item["question"])
        ans_simple = simple(res["answer"])
        got_sec = extract_section_num(res["section"])

        if item["section"] is None:
            if res["section"] is None and "ask hr" in ans_simple:
                not_covered_correct += 1
            else:
                wrong_items.append({"id": item["id"], "question": item["question"], "expected": "ask HR", "got": res})
        else:
            if res["section"] is None and "ask hr" in ans_simple:
                covered_false_refusal += 1
                wrong_items.append({"id": item["id"], "question": item["question"], "expected": item["section"], "got": res})
                continue

            sec_ok = got_sec == item["section"]
            fact_ok = all(re.search(rf"\b{re.escape(f)}\b", ans_simple) for f in item["must_include"])
            if sec_ok:
                right_section += 1
            if fact_ok:
                right_fact += 1
            if not (sec_ok and fact_ok):
                wrong_items.append({
                    "id": item["id"],
                    "question": item["question"],
                    "expected_section": item["section"],
                    "expected_facts": item["must_include"],
                    "got": res,
                })

    return {
        "total_questions": len(eval_items),
        "covered_questions": covered_total,
        "uncovered_questions": uncovered_total,
        "right_fact": f"{right_fact}/{covered_total}",
        "right_section": f"{right_section}/{covered_total}",
        "not_covered_ask_hr": f"{not_covered_correct}/{uncovered_total}",
        "covered_false_refusal": f"{covered_false_refusal}/{covered_total}",
        "wrong_items": wrong_items,
    }


def main() -> None:
    handbook_path = ROOT / "data" / "handbook.md"
    eval_path = ROOT / "tests" / "eval_questions.json"
    eval_items = json.loads(eval_path.read_text(encoding="utf-8"))

    # Warm up model before timing queries
    build_retrieval_index(handbook_path)

    report = {
        "chunking": evaluate_chunking(eval_items, handbook_path),
        "retrieval": evaluate_retrieval_methods(eval_items, handbook_path),
        "end_to_end_qa": evaluate_end_to_end_qa(eval_items),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
