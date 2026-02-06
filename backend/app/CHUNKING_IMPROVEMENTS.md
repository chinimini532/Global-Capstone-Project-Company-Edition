# Chunking Evaluation: Baseline vs Optimized

## Scope
This branch evaluates document chunking behavior only.
Frontend, embeddings, and retrieval logic are unchanged.

## Files Modified
- backend/app/document_processor.py
- backend/test_chunking_metrics.py

## Evaluation Artifacts
- backend/app/data/chunking_metrics_baseline.jsonl
- backend/app/data/chunking_metrics_optimized.jsonl

## What Problems Were Addressed (Professor Guidelines)

### (A) Failure-Focused RAG
Baseline failures:
- Several documents produced **0 chunks**
- Result: documents were silently dropped from retrieval

Optimized behavior:
- All documents now produce **at least one chunk**
- Small chunks are preserved and flagged using `min_chunk_violations`

### (C) Explainable / Trustworthy RAG
Each run records:
- chunk size statistics
- oversized paragraph count
- min chunk violations
- execution timings
- git commit, python version, platform, CUDA availability

This makes chunking behavior auditable and reproducible.

### (D) Offline / Air-Gapped Compatibility
- No external APIs used
- Fully local execution
- Metrics stored as JSONL for offline analysis

## Summary Table

| File | Baseline Chunks | Optimized Chunks | Outcome |
|-----|----------------|------------------|--------|
| dataset_with_graphs.pdf | 0 | 1 | Fixed zero-chunk failure |
| scanned_power_plant_document.pdf | 0 | 1 | Fixed zero-chunk failure |
| test_document.txt | 0 | 1 | Fixed zero-chunk failure |
| power_plant_data_korean.txt | 1 (955 tokens) | 3 (≤512 tokens) | Chunk size enforced |
| power_plant_data_hybrid.txt | 1 (1380 tokens) | 2 (still oversized) | Known limitation |

## Known Remaining Issue
- Extremely long paragraphs without punctuation can still exceed chunk size.
- Planned fix: fallback token-window split when sentence splitting fails.

## Status
Ready for review and merge into main if approved.
