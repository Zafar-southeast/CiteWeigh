# Reproducing CiteWeigh

## 1. Compute environment

The recorded ACL-OCL setup used a Colab NVIDIA L4 with 23.7 GB available VRAM and reported PyTorch 2.14.1+cu130. The supplied notebooks install their required packages in their setup cells. The exact historical package lockfile was unavailable, so the repository requirements list packages without claiming exact environment reconstruction. For SPECTER2, use a separate notebook runtime and its specific adapters / Hugging Face dependency setup. For Qwen3, use the version constraint in the Qwen3 cell. Only execute all baseline cells in the same environment if their dependency versions are compatible.

The notebooks are intended for Colab/Kaggle with a CUDA GPU. Disk use includes multi-GB raw archives and learned artifacts (the ACL-OCL full-text archive alone is approximately 6 GB). Use persistent storage and sufficient space.

## 2. Data preparation

- ACL-OCL uses the [WINGNUS/ACL-OCL](https://huggingface.co/datasets/WINGNUS/ACL-OCL) dataset (metadata acl-publication-info.74k.v2.parquet, archive Full_text_JSON.tar.gz). The setup cell retrieves source files and checks file sizes.
- RefSeer uses the distribution linked by [DualLCR](https://github.com/zoranmedic/DualLCR). Its setup attempts the linked CiteBART/DualLCR download with gdown. If automatic download is unavailable, place the source files in the notebook's RefSeer raw directory. The default code builds a reference-preserving inventory of 70,000 papers and caps eligible historical mentions according to its settings.
- SciCite setup cells fetch the [AI2 archive](https://s3-us-west-2.amazonaws.com/ai2-s2-research/scicite/scicite.tar.gz) when needed.

Follow the applicable dataset licenses. The repository does not include copies of the raw source papers. The default directories are MyDrive/usegate_lcr_pilot for ACL-OCL and MyDrive/usegate_lcr_refseer for RefSeer within Colab's Drive mount. These are directory conventions. Adapt WORK_DIR and ACL_DIR to your own storage.

## 3. Ordered experimental stages

1. Open the appropriate model notebook and use an isolated work directory. Execute setup and Stage E0 to produce the paper and citation-context tables.
2. Train the SciCite intent classifier and calibrate its scores. The RefSeer notebook can reuse the ACL-OCL run's intent checkpoint and calibration. Run the ACL-OCL intent stage first to reproduce the original shared intent model.
3. Train the generic and role-adaptive SciBERT retrieval encoder, then generate document/query representations and historical context embeddings.
4. Train the history heads, select temporal decay and calibrate scores, then fit the reliability gate. Keep test data outside hyperparameter selection.
5. Train the listwise cross-encoder variants, choose reranking weights from the validation set, and save trained weights.
6. Freeze settings. The test stage is controlled by RUN_LOCKED_2021_TEST or RUN_LOCKED_TEST. It is disabled at setup in both public model notebooks. Enable it only for a deliberate independent test reproduction.

The recorded seed is 42. The model notebook uses four intent epochs, five dense encoder epochs, twelve history-head epochs, up to forty gate epochs, and five cross-encoder epochs. Frozen v6_cal_params and v6_eta_params are copied into each dataset's frozen folder. The notebooks may regenerate these when executed. Use a separate directory to preserve the released record.

## 4. Frozen chronological manifests

| Corpus | Encoder train | Calibration | Gate | Reranker | Validation | Test |
|---|---:|---:|---:|---:|---:|---:|
| ACL-OCL | 8,000 (through 2018) | 900 (2019) | 1,000 (2019) | 1,200 (2019) | 1,200 (2020) | 1,500 (2021) |
| RefSeer | 8,000 (through 2010) | 900 (2011) | 1,000 (2011) | 1,200 (2011) | 1,200 (2012) | 1,500 (2013) |

The supplied NPZ files store mention-row indices. They are only meaningful against exactly the same processed table and ordering. All six subsets have disjoint indices. This by itself does not establish manuscript disjointness or candidate identity. Compare a regenerated manifest against the supplied arrays before treating a rerun as matched. The RefSeer archive records years [2004, 2010, 2011, 2012, 2013].

Run baseline cells independently, after producing the same e0_papers, e0_mentions, and v6_splits_manifest files in the selected work directory. Select DATASET = "acl" or "refseer" in that cell. These runners include test evaluation. Run them only after finalizing the protocol.

## 5. Results and verification

The locked Drive text summaries for both corpora terminated partway into the slice JSON object. The original ACL-OCL notebook console records the cause: tuple-valued DataFrame column keys cannot be serialized as JSON object keys. The completed top-level fields (model and ablation metrics, fixed-pool scores, bootstrap intervals and latency) were recovered exactly into valid JSON and CSVs. Original incomplete exports are retained under each dataset's original folder.

The public copies flatten the slice table headers to strings and serialize record lists, writing the file via a temporary path before replacement. They also remove the unconditional True test switch in the ACL-OCL final cell. The historical console traceback is retained as part of the recorded output. These changes affect export and execution control only. No model fitting or evaluation was rerun.

Diagnostic slice rows use the four-decimal precision shown in the manuscript. ACL-OCL rows match the notebook's printed diagnostic tables. The RefSeer notebook does not retain the final cell output and its incomplete export lacks the slice records, so those rows are manuscript-reported. The original validation summaries, calibration, reranking parameters and frozen manifests are included without numeric changes.

The three current RefSeer aggregate baseline JSONs cover seven per-query CSV variants. Their query IDs match the released RefSeer test index sequence exactly, and the means of all six metrics match the saved aggregate JSONs to floating-point precision. An older SAA-only aggregate JSON conflicted with the current saved CSV and later SAA+CE JSON and is not included. Its original file hash is recorded in source_provenance.json.

The other manuscript baseline values remain descriptive aggregates. The first two ACL-OCL baseline values came from author-supplied interval midpoints. There were no completed matching run files available for those ACL-OCL baselines, the ACL-OCL Qwen3 run, or the final CRM and Profiler/DAVINCI rows of either dataset. The baseline notebook does contain code for these methods. See results/external_comparisons_reported.csv for per-row provenance.

The released model results are aggregate summaries. Model per-query output files were not available in the Drive folders, so paired inference against external baselines cannot be reconstructed from this release. Pretrained checkpoints and auxiliary supervision may postdate test years. RefSeer is a reference-preserving retrospective core, and single observed references need not exhaust all appropriate citations.

## 6. Release verification

Run python scripts/verify_artifacts.py from the repository root to verify the saved artifacts without training, then python scripts/sanity_checks.py for synthetic model-equation checks. Neither script runs model inference. Notebook code cells were also checked for Python syntax after excluding IPython shell commands. End-to-end GPU execution was not repeated when preparing the public files.
