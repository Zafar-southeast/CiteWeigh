# CiteWeigh: Intent-Aware and Reliability-Guided Fusion of Historical Evidence for Local Citation Recommendation

Official implementation, evaluation protocol, and locked experimental artifacts for **CiteWeigh**, a two-stage Local Citation Recommendation (LCR) framework that combines intent-stratified reliability gating with historical citing-context evidence.

---

## Overview

Local Citation Recommendation aims to identify the exact reference cited at a specific masked slot (`[TARGET_CITE]`) within a scientific manuscript. While prior citing contexts provide rich community-level signals about how a paper is used, unstratified historical aggregation introduces noise and fails under cold-start conditions.

**CiteWeigh** addresses this via:
1. **Chronological Anti-Leakage Protocol:** Strict temporal filtering (`paper_year < split_year`) on both candidate pools and historical citing-context archives.
2. **Hybrid Retrieval:** Combines lexical (`BM25`) and fine-tuned role-adaptive scientific dense retrieval (`SciBERT`).
3. **Intent-Aware Reliability Gating:** Dynamically weighs historical citing evidence based on citation intent and historical support reliability, falling back gracefully for cold-start papers.
4. **Evidence-Enhanced Listwise Cross-Encoder Reranking:** Reranks the top-30 candidates using native text (title + overlap-selected abstract sentences) augmented with gated historical citing sentences.

---

## Benchmarks & Chronological Splits

All experiments use frozen chronological manifests (`v6_splits_manifest`) with disjoint splits (`enc_tr`, `cal`, `gate`, `rerank`, `val`, `test`):

| Dataset | Tag | Rerank Train | Validation | Locked Test ($n$) | Candidate & History Cutoff |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **RefSeer** | `refseer_pure_70k` | 2011 | 2012 | **2013** ($1{,}500$) | Strictly `< split_year` |
| **ACL-OCL** | `pct100` | 2019 | 2020 | **2021** ($1{,}500$) | Strictly `< split_year` |

---

## Repository Structure

```text
CiteWeigh/
├── README.md
├── .gitignore
├── scripts/
│   ├── baseline_specter2_ce.py
│   ├── baseline_saa_duallcr_ce.py
│   ├── baseline_bm25_qwen3_06b.py
│   └── baseline_crm_davinci.py
└── artifacts/
    ├── refseer/          # Locked 2013 test per-query CSVs and JSON summaries
    └── acl/              # Locked 2021 test per-query CSVs and JSON summaries
