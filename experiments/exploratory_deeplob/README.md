# Exploratory FI-2010 Teacher A

This folder contains a Colab-ready, exploratory DeepLOB-style CNN-LSTM pipeline. It is not an exact reproduction of DeepLOB and its inferred segments are **not verified stock/day boundaries**. Results must be described as exploratory and conditional on the candidate segmentation.

## Data used

Only the complete NoAuction, ZScore, CF_2 **training** matrix is used:

`Extracteed/BenchmarkDatasets/NoAuction/1.NoAuction_Zscore/NoAuction_Zscore_Training/Train_Dst_NoAuction_ZScore_CF_2.txt`

The expected file has shape `149 x 77,909`, size 185,735,354 bytes, and SHA-256 `a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805`. The code validates the hash by default. It does not load or name a CF_2 testing path.

The model uses the first 40 feature rows in the established per-level order: ask price, ask volume, bid price, bid volume for levels 1 through 10. It does not re-normalize features. Labels are encoded by the existing loader as 0=Up, 1=Stationary, and 2=Down. The selected target is configured by source label row number (default row 145); no horizon name is assigned.

## Candidate segmentation and limitations

The exploratory candidates use zero-based starts `[0, 8533, 20973, 31860, 49291]`, ending at the 77,909-observation file boundary. These positions were previously detected in the NoAuction DecPre CF_2 **training** file. The candidate source file SHA-256 is `07dc8940b76df7f7fe82f6301b8510bc78ad385930defb212a6a75aaabe8842a`. The five target rows were checked for exact columnwise equality between the local DecPre and ZScore CF_2 training files, supporting positional transfer of these offsets across the two training representations. That comparison does not establish stock identity, day identity, serialization order, or chronological continuity. The pipeline labels them as inferred candidates throughout its metadata.

Each candidate segment is split chronologically into training and validation **raw observations** before windows are made. The partition ranges are disjoint. Windows use only observations from their own partition and candidate segment. This deliberately sacrifices the first `sequence_length - 1` validation observations in each candidate segment so validation sequences do not reuse training inputs. No candidate segment is silently omitted; counts and any exclusion reason are recorded.

The row-to-horizon mapping is unresolved. To reduce future-label leakage conservatively, the pipeline excludes the final **10 representation-step endpoints** of every training partition and every candidate segment. Thus, no training target endpoint is within ten observations of its training/validation boundary, and no retained endpoint is within ten observations of its candidate-segment end. The same positional rule applies to all five label rows; it does not establish which horizon belongs to any row. Metadata records the purge policy, its rationale, and that the mapping remains unverified. This policy assumes the documented maximum horizon of ten representation steps is an upper bound on label lookahead; exact endpoint convention in the source label-generation process remains unresolved.

The sequence window remains exactly `sequence_length` consecutive feature observations ending at the target observation. Purging changes eligible target endpoints, not the input-window length. Reported class distributions and sequence counts are recomputed from the post-purge endpoints.

The candidate segmentation and the absence of verified endpoint-label handling mean this is **not a validated temporal benchmark**. Do not describe its scores as verified stock/day-generalization results.

## Google Colab smoke test

The notebook runs a capped smoke test: one epoch, batch size 128, random seed 42, at most 4,096 training windows and 1,024 validation windows. Within each inferred candidate segment, it selects evenly spaced sequence indices proportionally to that segment's available windows, then returns indices in chronological order. The existing raw-observation split, candidate-segment restrictions, and fixed 10-step endpoint purge remain in force. The smoke subset does not replace the full experiment configuration.

Run it as follows:

1. Open `teacher_a_colab.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → GPU**.
3. Connect to the runtime.
4. Run notebook cells sequentially from top to bottom.
5. Confirm the GPU model is printed and the dataset SHA-256 check passes.
6. Confirm the data preparation summary matches the configured experiment, including candidate segment counts, purge policy, and smoke subset sizes.
7. Execute the one-epoch smoke-test training cell; confirm it saves the checkpoint and one-row history.
8. Execute the next cell to reload the checkpoint, evaluate validation loss/accuracy/macro-F1, and verify the `[batch_size, 3]` inference output.
9. Inspect `smoke_test_report.json` in the new Google Drive smoke-test run folder.

The first setup cells request the Drive project and CF_2 training-file paths with configured defaults; users do not need to edit Python source. If the GPU is unavailable, the notebook records failure and stops without CPU fallback. Only missing NumPy, PyTorch, or scikit-learn dependencies are installed in the Colab runtime. It does not load CF_2 test data.

Each run is written to a unique timestamped folder under `FI2010_Research/experiments/exploratory_deeplob/smoke_test/` to avoid overwriting previous runs. A successful run contains `best_checkpoint.pt`, `training_history.csv`, `smoke_test_report.json`, `config_used.json`, `data_summary.json`, `validation_metrics.json`, `class_distribution.json`, and `execution_log.txt`. The report marks success only when GPU use, hash verification, exactly one epoch, finite losses, validation macro-F1, checkpoint reload, inference shape, and test-data isolation checks all pass. A smoke test is not full training or a validated temporal benchmark.

## Configuration and outputs

Edit `config.json` before running to configure source target row, sequence length, per-segment validation fraction, CNN channels, LSTM hidden size/layers/dropout, optimizer, learning rate, batch size, epochs, weight decay, seed, and early-stopping patience. The default architecture uses CNN feature extraction over ten LOB levels, an LSTM over chronological observations, the final LSTM time step, and a three-logit classification head trained with cross-entropy.

Each run directory includes:

- `configuration.json` and `data_metadata.json`
- `class_distributions.json`
- `training_history.csv` (training/validation loss, training macro-F1, and validation macro-F1 after each epoch)
- `best_checkpoint.pt` selected by validation macro-F1
- `latest_checkpoint.pt` for resume
- `validation_metrics.json` with accuracy, macro/weighted F1, per-class precision/recall/F1/support, confusion matrix, parameter count, and checkpoint size
- `run_status.json` with `running`, `completed`, or `failed`

## Local checks

The synthetic tests do not load FI-2010 data or train a model. Run them from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest experiments\exploratory_deeplob\tests -q
```

Required runtime packages are NumPy, PyTorch, and scikit-learn. The notebook checks for these in Colab and installs only those found missing. No local GPU or CUDA setup is used.
