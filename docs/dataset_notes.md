# FI-2010 dataset audit notes

Audit date: 2026-11-14

Scope: read-only audit of the existing 5,000-column CF_2 samples, current loader, project reference files, local dataset metadata, and the original FI-2010 dataset paper. The samples and existing project files were not changed. No model or sequence code was run.

## Dataset sample attribution and license

The FI-2010 dataset record identifies the material as **CC BY 4.0**. The license permits redistribution when appropriate credit is provided, a license link is included, and changes are indicated. The two files in `FI2010_sample/` are derived samples containing the first 5,000 consecutive columns of the CF_2 training and testing matrices, respectively; this column selection is the modification made to the source data. Attribution: Adamantios Ntakaris, Martin Magris, Juho Kanniainen, Moncef Gabbouj, and Alexandros Iosifidis, “Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods,” FI-2010 dataset record, <https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649>, licensed under <https://creativecommons.org/licenses/by/4.0/>.

## Dataset files and sample audit

The project selects the NoAuction, ZScore branch, CF_2. The sample files are stored as row-major text matrices: each row is a feature or label series and each column is one consecutive observation. Both files contain the first 5,000 columns, as indicated by the existing `Extracter_Sample.py`, and are development subsets rather than complete CF_2 files or full days.

| File | Shape | Numeric/finite | Constant zero feature rows (1-based) |
| --- | ---: | --- | --- |
| `FI2010_sample/train_CF2_sample.txt` | 149 x 5,000 | All tokens parsed as finite numbers | 130, 131, 132, 136, 137, 138, 142, 143, 144 |
| `FI2010_sample/test_CF2_sample.txt` | 149 x 5,000 | All tokens parsed as finite numbers | 130, 131, 132, 136, 137, 138, 142, 143, 144 |

Each row had exactly 5,000 values. Feature rows 1-144 contain finite numeric values. Feature extrema across those rows are -61.73892 to 70.138288 in the training sample and -28.80354 to 38.034873 in the testing sample. The nine constant rows are all zero in both samples. Their semantics are not established here; they should be preserved.

Raw label counts are listed below in code order 1 / 2 / 3. Counts sum to 5,000 for every row.

| File | Row | Count for labels 1 / 2 / 3 | Percent for labels 1 / 2 / 3 |
| --- | ---: | ---: | ---: |
| Train | 145 | 1,489 / 2,141 / 1,370 | 29.78 / 42.82 / 27.40 |
| Train | 146 | 1,704 / 1,737 / 1,559 | 34.08 / 34.74 / 31.18 |
| Train | 147 | 1,833 / 1,481 / 1,686 | 36.66 / 29.62 / 33.72 |
| Train | 148 | 1,983 / 1,179 / 1,838 | 39.66 / 23.58 / 36.76 |
| Train | 149 | 2,159 / 829 / 2,012 | 43.18 / 16.58 / 40.24 |
| Test | 145 | 1,144 / 2,632 / 1,224 | 22.88 / 52.64 / 24.48 |
| Test | 146 | 1,355 / 2,171 / 1,474 | 27.10 / 43.42 / 29.48 |
| Test | 147 | 1,538 / 1,840 / 1,622 | 30.76 / 36.80 / 32.44 |
| Test | 148 | 1,762 / 1,383 / 1,855 | 35.24 / 27.66 / 37.10 |
| Test | 149 | 1,997 / 862 / 2,141 | 39.94 / 17.24 / 42.82 |

The sample checks were performed with the Python standard library, without NumPy or changes to either source file. They establish the on-disk matrix shape, numeric validity, constant feature rows, and raw label counts. They do not independently verify sample bytes against the original archive.

## Pre-Stage-2 loader behavior (audit baseline)

`loader.py` calls `numpy.loadtxt(..., dtype=float32)`, requires 149 rows, transposes rows 1-144 into an `(observations, 144)` feature array and rows 145-149 into an `(observations, 5)` label array, accepts raw labels only in `{1, 2, 3}`, subtracts one from labels, and checks feature values for finiteness. For these files, the expected shapes are `(5000, 144)` and `(5000, 5)` for each split. Its orientation and label conversion are consistent with the observed files.

At the time of this Stage 1 audit, the loader was inspected but not executed because NumPy was not installed. Its label assertion also ensured labels were finite and in the allowed set, although the explicit finiteness assertion only named features. It did not validate equal columns per row beyond what `loadtxt` requires, nor document label-row horizons. No sequence-generation implementation was present at that time.

## Verified facts

### File layout and labels

The official dataset record's Synopsis identifies rows 145-149 as five classification problems and states: “1 is for up-movement, 2 is for stationary condition and 3 is for down-movement.” This is an unpaginated metadata field. The original paper independently confirms the polarity on printed page 9 (Journal of Forecasting page 860), section 3.4: it assigns label 1 when relative mid-price change is at least +0.002, label 2 for changes from -0.00199 to +0.00199, and label 3 when change is at most -0.002. Thus the verified raw encoding is **1 = Up, 2 = Stationary, 3 = Down**. The opposite polarity reported by a secondary FI-2010 analysis conflicts with both the official metadata and the original paper and should not be used. `loader.py` subtracts one, so its model-class indices are 0 = Up, 1 = Stationary, 2 = Down.

### Horizons

The original paper describes five future projection horizons on printed page 9 (Journal of Forecasting page 860), section 3.4: next 1, 2, 3, 5, and 10 events “for our representations dataset.” It also explains that each representation contains ten consecutive underlying events (printed page 8, Journal of Forecasting page 859); therefore, the corresponding underlying-event scale is 10, 20, 30, 50, and 100. State the unit when referring to a horizon.

The original paper presents the horizon list in ascending order and its results tables (printed pages 11-13; Journal of Forecasting pages 862-864) identify the corresponding prediction tasks as labels 1, 2, 3, 5, and 10. The official metadata says rows 145-149 are the five classification problems, but does not state which row is which horizon. Neither source explicitly binds file row 145, 146, 147, 148, or 149 to a horizon. Therefore, an ascending row-to-horizon assignment (145→1, 146→2, 147→3, 148→5, 149→10) is consistent with the paper's presentation, but **is not confirmed as the released file serialization**. Verify it from an authoritative data-generation specification, source code, or a direct producer statement before naming a selected row by horizon.

### Feature content

The original paper says the 144-dimensional representation is based on Kercheval and Zhang (2015), and describes three broad groups: raw 10-level bid/ask price and volume data; features describing LOB state using past information; and time-sensitive features. Its feature-set table describes groups `u1` through `u9`: basic 10-level LOB values; spreads and mid-prices; price differences; price/volume means; accumulated price/volume differences; price/volume derivatives; average event-type intensities; relative intensity comparisons; and limit-activity acceleration. This describes the content families, but not the complete 1-based serialized column/row mapping used in the released 144-vector.

Therefore the exact meaning and ordering of every feature index 1-144 is **not verified**. Do not assert a DeepLOB reshape convention or remove constant rows based on an inferred index map. The often repeated account that rows 1-40 are raw book levels and 41-144 are derived features is not an index-by-index mapping established by the official record or the cited original paper; retain it only as an unverified secondary-source hypothesis.

### Normalization

The official record says the files are normalized and distinguishes ZScore, MinMax, and decimal-precision variants. The original paper defines Z-score normalization feature-wise as subtracting the feature mean and dividing by its standard deviation, with a population-style divisor `N` in the displayed variance expression. The current files' branch name and selected source path identify them as ZScore data.

The sources reviewed do not establish the exact population used to calculate the means and standard deviations for each released file (for example, per stock/day, per fold, or globally), nor whether those statistics were fit independently of test periods. Treat the supplied ZScore values as already normalized; do not apply another global normalization without resolving provenance. If a separate learned transform is later introduced, fit it on training observations only.

### Anchored cross-validation and overlap

The original paper describes day-based anchored forward cross-validation over ten days: each fold adds one day to the training history, while its test window is one day and moves forward. The official dataset metadata gives the overlap explicitly: fold 1 has one training day and one testing day; fold 2 training includes both the prior fold's training and testing data and has the next day as test; the pattern continues. Thus CF_1 through CF_9 have cumulative training histories of 1 through 9 days and rolling one-day test windows. A day used as a test period in one fold becomes part of the training history of later folds. The folds are not independent. All files include observations for the five stocks.

The 5,000-column samples contain only the first 5,000 consecutive columns of the CF_2 train and test source matrices according to the existing extraction script and project instructions. Their exact stock/day coverage is not established by this sample audit. Do not call either sample a full day, all CF_2 observations, or the full dataset.

## Local project references inspected

- `73eb48d7-4dbc-4a10-a52a-da745b47a649-metadata.json` and `.xml`: local FAIRdata record metadata, including the dataset synopsis, row boundaries, label meanings, normalization variants, and cumulative fold description. Dataset landing page: <https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649>.
- `FI2010_LOB_Distillation_Project_Brief.docx`: project scope and research constraints. It appropriately flags feature ordering, label horizon, fold overlap, and normalization provenance as checks, and warns against treating the sample as final evidence.
- `Order of Tasks LOB Distillation Project.pdf`: task plan. It calls for selecting a horizon/threshold and normalized/raw variant before modeling, train-only normalization for any new preprocessing, chronological splits, and final test use once. The plan is not a source for FI-2010 feature or horizon metadata.
- `QC Blog Post Group 11 - Knowledge distillation model reduce inference latency in an order book training.docx`: draft research framing. Its FI-2010 descriptions are planning notes, not authoritative dataset metadata; its claims about feature selection and horizon should be reconciled with this document before use.

The local project brief and task plan are useful records of project decisions and open questions, not primary evidence for the dataset specification. Their statements that horizon and threshold still need to be fixed are compatible with the source findings: the available horizons and the original threshold are documented, but this project has not yet selected a target row/horizon.

## Unresolved questions and safe next checks

1. Obtain an authoritative feature-index-to-semantic-variable map for all 144 dimensions, including flattening order and any lag layout.
2. Confirm which horizon corresponds to each label row (145-149) using the released dataset's technical documentation or producer source code.
3. Establish the population/scope used for the released ZScore statistics, and whether train/test or fold periods share normalization statistics.
4. Establish stock/day boundaries and exact source ranges for these 5,000-column subsets if needed for later sequence or split decisions.
5. Confirm whether the project will select one target row or evaluate all five. Keep the choice pending until item 2 is resolved.

No Stage 2 loader or sequence pipeline work was performed during the Stage 1 audit described above.

## Stage 2 data-pipeline implementation note

The Stage 2 implementation in `loader.py` keeps the original `load_fi2010(path)` interface and output layout while raising descriptive `ValueError`s for malformed dimensions, non-finite data, and invalid raw labels. It returns `X` with shape `(observations, 144)` and dtype `float32`, and `y` with shape `(observations, 5)` and dtype `int64`, encoded as 0/1/2. It preserves all feature rows, including the nine audited constant-zero rows, and applies no additional normalization.

`make_sequences` defaults to sequence length 100 and target index 0 (a row position only; not a horizon name). It aligns each target to the final observation in its window and preserves chronological order. It requires `segment_starts`, a sorted sequence of zero-based starts beginning with 0. Windows are built only within those segments. `make_split_sequences` invokes sequence construction separately for training and testing arrays, so no window can cross the train/test boundary. For a confirmed single continuous segment of 5,000 observations at length 100, expected shapes are `(4901, 100, 144)` and `(4901,)`.

### Stock/day boundary investigation

The sample extraction script takes columns `0:5000` from each matching CF_2 train/test file. Project metadata states that CF files contain information for all five stocks and describes CF_2 as a cumulative day-based fold. However, the sample matrices contain only 144 feature rows and five target rows; they contain no explicit stock identifier, day identifier, or segment marker. The available project metadata and scripts do not map column offsets within these files to stock/day boundaries. The existing heuristic jump checks are explicitly labeled unverified. Consequently, this investigation cannot establish whether either 5,000-column sample crosses a stock or trading-day boundary. The sequence API therefore refuses to assume a single continuous segment: callers must provide verified segment starts, and `(0,)` is appropriate only after continuity of the entire supplied array is established.

Automated tests were added in `tests/test_loader.py` for loading shapes and encodings, preservation of constant-zero rows, chronological windows, final-observation target alignment, target/length validation, segment boundaries, and separate train/test sequence construction. They were not executed because NumPy is unavailable in the current Python environment. No model training or benchmarking was performed.

### Follow-up audit: complete CF_2 stock/day organization and boundaries (2026-11-14)

The complete extracted NoAuction/ZScore CF_2 files were scanned with Python's standard library, without changing them. Every one of the 149 rows had an equal number of whitespace-separated values within its file, with no blank rows:

| File | Bytes | Rows | Observations per row | Target values seen in each label row |
| --- | ---: | ---: | ---: | --- |
| `Train_Dst_NoAuction_ZScore_CF_2.txt` | 185,735,354 | 149 | 77,909 | 1, 2, 3 |
| `Test_Dst_NoAuction_ZScore_CF_2.txt` | 68,027,738 | 149 | 28,535 | 1, 2, 3 |

**Authoritatively confirmed organization:** the original paper reports five stocks over ten consecutive trading days. Section 3.1 says the source ITCH feed is day-specific and market-wide, then describes conversion to intermediate day-by-day and stock-specific HDF5 files and processing the ten days for five stocks. Table 1 names the five stocks. The official dataset record says every released train/test file contains all five stocks and describes the anchored folds: CF_2 training consists of the prior fold's training and test data (two days total), and CF_2 testing is the next day. Thus the full CF_2 train and test files cover different day spans, each across the five-stock universe.

**Confirmed from direct file inspection:** the final CF_2 text matrices are flat 149-row matrices with no designated stock-ID, day-ID, timestamp, or segment-marker row. The local extraction scripts copy column ranges but do not attach identifiers. The scripts that inspect large feature jumps explicitly label these as unverified heuristics; this audit did not use jumps to infer boundaries.

**Not established:** the serialization order of stock/day blocks in the final text matrices; exact zero-based start/end columns for each stock or stock-day; whether those blocks are simple contiguous runs or interleaved; and whether labels at the edge of a segment look forward across a stock/day boundary. The official sources establish that all five stocks and the fold's days are included, but do not publish column offsets for the released flattened CF files. Therefore exact boundaries cannot be recovered from the local complete matrices or metadata. The first-5,000-column samples also have unknown stock/day coverage.

**Sequence implications:** `loader.py` preserves column order, but adjacency in the flat file is not evidence that neighboring observations belong to the same stock and day. Its `segment_starts` requirement remains appropriate; no loader change is warranted. Do not pass `(0,)` on the assumption that an entire CF_2 file or sample is one continuous segment. Do not generate boundary-sensitive sequences from these files as if their segments were verified. A scientifically defensible next step is to seek producer preprocessing code or a release containing stock/day identifiers and offsets. If none is available, report that the supplied flattened files cannot support a verified boundary-safe sequence benchmark; any experimental segmentation must be labeled unverified and cannot be justified by value jumps alone.

Source locations: Ntakaris et al. (2018), section 3.1, journal pp. 855-856 (raw day-specific/market-wide ITCH and intermediate day-by-day/stock-specific files), and Table 1, journal pp. 856-857 (five stocks); official Etsin dataset record, unpaginated Synopsis (all-stock fold files and fold overlap). [Original paper PDF from the University of Edinburgh repository](https://www.pure.ed.ac.uk/ws/portalfiles/portal/306223718/NtakarisEtalJF2018BenchmarkDatasetForMid_Price.pdf); [official Etsin FI-2010 dataset record](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649). These statements distinguish raw/intermediate-file organization from the released 149-row CF text serialization; the paper does not specify final column-boundary offsets.

### Baseline validation protocol update (2026-11-14)

The baseline workflow now follows the official fold progression instead of taking a tail split from CF_2 training:

| Role | File | Official fold interpretation |
| --- | --- | --- |
| Candidate fitting | `NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_1.txt` | CF_1 training day |
| Hyperparameter selection/validation | `NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_1.txt` | The following CF_1 testing day |
| Final refit | `NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_2.txt` | CF_1 training plus CF_1 testing days (two days total) |
| Final evaluation | `NoAuction_Zscore_Testing/Test_Dst_NoAuction_ZScore_CF_2.txt` | The next day after CF_2 training |

All four corresponding files were confirmed present in the local extracted NoAuction/ZScore tree. The authoritative Etsin metadata says each train/test fold file contains all five stocks; CF_1 is one training day and one testing day, and CF_2 training incorporates the two datasets from CF_1 while CF_2 testing is the next day. The original paper describes the protocol as day-based anchored forward cross-validation, increasing training by one day per fold and testing on a rolling one-day window (Ntakaris et al., 2018, section 3.4, journal p. 858). Thus the split has an officially documented day-level temporal interpretation, even though each flat file's within-day stock ordering and exact stock/day column offsets are unknown.

CF_1 testing is used only for model selection; after selection, each model is refit using all CF_2 training observations. CF_2 testing is not opened by the runner until all configurations have been selected. This separation prevents CF_2 test metrics from influencing tuning. It does not establish independent observations across stocks or remove all possible dependence at day boundaries. Exact stock/day serialization boundaries remain unavailable.

The published data are already normalized ZScore features, so this pipeline adds no scaler. The paper specifies feature-wise ZScore normalization, but the available paper and dataset metadata do not establish the statistics' population (per file, fold, stock/day, or globally) or prove that test-period observations were excluded when those statistics were calculated. This remains a possible upstream normalization leakage concern and must be kept explicit when interpreting model results.

The baseline report now records class distributions for CF_1 fitting, CF_1 validation, CF_2 refitting, and CF_2 testing. The majority-class comparator is selected from the relevant fit labels (CF_1 training for its validation predictions; CF_2 training for its final test predictions), with ties resolved by lowest encoded class ID. No class weighting is applied to the Logistic Regression, Random Forest, or LightGBM candidates.

## Sources

1. Ntakaris, A., Magris, M., Kanniainen, J., Gabbouj, M., and Iosifidis, A. (2018). “Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods.” *Journal of Forecasting*, 37(8), 852-866. Original paper (Tampere University repository): <https://trepo.tuni.fi/bitstream/handle/10024/214333/Ntakaris_et_al_2018_Journal_of_Forecasting.pdf?sequence=1>. Relevant locations: printed p. 8 / journal p. 859, representation construction; printed p. 9 / journal p. 860, section 3.4, horizons and threshold-to-label polarity; printed pp. 11-13 / journal pp. 862-864, result tables labeled by horizon. The same work is available as arXiv: <https://arxiv.org/abs/1705.03233>.
2. FI-2010 dataset record, “Benchmark Dataset for Mid-Price Forecasting of Limit Order Book Data with Machine Learning Methods,” FAIRdata Etsin: <https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649>. The local JSON/XML metadata files are exports for this record.
3. Kercheval, A. N. and Zhang, Y. (2015), the feature representation cited by Ntakaris et al. for the 144-dimensional LOB inputs. Its exact serialized index map was not located in the sources reviewed for this audit; no rowwise mapping is inferred here.
