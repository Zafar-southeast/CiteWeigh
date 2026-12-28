# CiteWeigh: Learning When to Rely on Citation History for Local Citation Recommendation

CiteWeigh recommends scientific references for a specific masked citation position. It complements titles and abstracts with earlier citing passages, using citation intent and evidence reliability to determine when that history should influence retrieval and ranking.

![CiteWeigh architecture](figures/architecture.svg)

## Method

- **Intent-conditioned representations:** SciBERT and SciCite provide citation-role signals. Role-adaptive dense retrieval and BM25 model intrinsic paper content.
- **Historical retrieval:** Source-bounded, temporally eligible citing contexts form generic and role-specific profiles, with hierarchical backoff for sparsely observed roles.
- **Reliability-aware fusion:** A learned query–candidate gate weights a pool-centered historical residual and retains the content score when usable history is absent.
- **Passage-enhanced reranking:** A SciBERT cross-encoder reranks the top 30 candidates with native text and selected passages from distinct earlier citing papers.

## Locked chronological evaluation

| Dataset | Candidate inventory | Calibration / gate / rerank training | Validation | Test | Test queries / manuscripts |
|---|---|---|---|---|---|
| ACL-OCL | Full eligible ACL-OCL inventory | 2019 | 2020 | 2021 | 1,500 / 175 |
| RefSeer | Reference-preserving 70,000-paper core | 2011 | 2012 | 2013 | 1,500 / 233 |

Eligible papers and citing passages must predate the query year. The RefSeer inventory is a reference-preserving retrospective core.

### Main results

The following values are rounded from the locked Drive summaries. The content-only comparison uses matched retrieval and reranking controls on each corpus.

| Dataset | Model | MRR@10 | nDCG@10 | R@5 | R@10 | R@20 | R@100 |
|---|---|---:|---:|---:|---:|---:|---:|
| ACL-OCL | Hybrid-Content-CE | 0.3165 | 0.3527 | 0.4053 | 0.4687 | 0.5140 | 0.6300 |
| ACL-OCL | **CiteWeigh** | **0.3781** | **0.4141** | **0.4693** | **0.5280** | **0.5773** | **0.6853** |
| RefSeer | Hybrid-Content-CE | 0.3143 | 0.3563 | 0.4233 | 0.4893 | 0.5533 | 0.6800 |
| RefSeer | **CiteWeigh** | **0.3504** | **0.3948** | **0.4653** | **0.5353** | **0.5940** | **0.7260** |

Relative MRR@10 improvements over the matched content-only pipeline are 19.5% on ACL-OCL and 11.5% on RefSeer. The manuscript-clustered paired 95% bootstrap intervals for the absolute MRR@10 differences are [0.0480, 0.0762] and [0.0268, 0.0462], respectively. These intervals are conditional on the fitted runs.

### Artifact-backed RefSeer comparisons

These three baseline runs have saved query-level metrics and aggregate JSONs. All seven available baseline CSV variants contain the same 1,500 mention indices in the same order as the RefSeer test manifest, and all six metric means match their accompanying aggregate JSONs.

| Model | MRR@10 | nDCG@10 | R@5 | R@10 | R@20 | R@100 |
|---|---:|---:|---:|---:|---:|---:|
| SPECTER2 + CE | 0.2010 | 0.2236 | 0.2627 | 0.2947 | 0.3160 | 0.4520 |
| Adapted SAA-DualLCR + CE | 0.2793 | 0.3231 | 0.3847 | 0.4627 | 0.5140 | 0.6960 |
| BM25 + Qwen3 embedding + Qwen3 reranker | 0.2936 | 0.3437 | 0.4147 | 0.5040 | 0.5740 | 0.7060 |

Other external-method aggregates from the manuscript appear in the [comparison CSV](results/external_comparisons_reported.csv), with explicit provenance for each row. Available artifacts do not support paired tests against all external baselines.

### Additional analyses

- [Controlled configurations and ablations](results/controlled_comparisons.csv) (17 configurations per corpus)
- [Paired bootstrap intervals](results/bootstrap_intervals.csv) (seven comparisons, four metrics per corpus)
- [Fixed-pool MRR](results/fixed_pool_mrr.csv)
- [Historical coverage, role and cue diagnostics](results/diagnostics_reported.csv) (rounded manuscript values; ACL-OCL also appears in the notebook console)
- [Cross-encoder latency](results/reranking_latency.csv) (excludes retrieval and archive construction)
- [RefSeer baseline artifact audit](results/refseer/baseline_artifact_audit.csv)

The generic-history reranker slightly outperforms the full role-aligned model on ACL-OCL MRR@10. The reverse holds on RefSeer. The paired intervals for these differences include zero. This supports historical evidence augmentation while leaving the choice of role-conditioned versus generic passage selection open.

## Code and reproduction

| Notebook | Contents |
|---|---|
| [ACL-OCL](notebooks/CiteWeigh_ACL_OCL.ipynb) | Full pipeline, recorded evaluation console and diagnostic output |
| [RefSeer](notebooks/CiteWeigh_RefSeer.ipynb) | RefSeer core construction, training and chronological evaluation |
| [Baselines](notebooks/CiteWeigh_Baselines.ipynb) | SPECTER2, adapted SAA-DualLCR, Qwen3, adapted CRM and Profiler/DAVINCI runners |

See [reproducibility.md](docs/reproducibility.md) for dataset acquisition, run order, frozen artifacts, environment and caveats. The notebooks include their Colab setup cells. Use a fresh workspace and leave the model's locked-test flag disabled during validation.

Inspect the saved aggregates and manifests without model training:

~~~bash
python -m pip install numpy
python scripts/verify_artifacts.py
python scripts/sanity_checks.py
~~~

### Repository layout

~~~text
notebooks/      Main model and baseline experiment notebooks
results/        Locked metrics, frozen manifests, baseline outputs and diagnostics
figures/        Architecture diagram
docs/           Reproduction instructions and provenance
scripts/        Artifact verification and synthetic mathematical checks
~~~

The original project used the internal name UseGate-LCR. Checkpoint filenames, configuration identifiers (E1–E6) and historical result keys remain compatible with the recorded runs. The public copies remove transient notebook session metadata and correct a final JSON-export issue and an unconditional test-unlock assignment. Recorded scores are unchanged. Raw corpora, cached embeddings and large checkpoints are not distributed here.

## License

The repository retains its existing [Apache License 2.0](LICENSE). Third-party datasets, pretrained models and external resources remain subject to their respective licenses.
