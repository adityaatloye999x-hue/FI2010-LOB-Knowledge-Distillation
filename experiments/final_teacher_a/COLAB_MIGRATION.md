# Teacher A optimization: Colab setup

## Files to put in Google Drive

Upload these two files anywhere under your Google Drive. The notebook discovers them by exact content and filename, so their folders do not need to match a prescribed layout.

- `colab_source_bundle_v2.zip` from this directory. It contains the current trainer, model/data/metric modules, loader, and audited split provenance; it contains no market data.
- `Train_Dst_NoAuction_ZScore_CF_2.txt`, the training-only matrix. The local copy used to verify this notebook is `kaggle_upload/dataset/Train_Dst_NoAuction_ZScore_CF_2.txt`, SHA-256 `a00007ead37685a33349d3914ed3f652bc5ccc6706aa46677795643825445805`, dimensions 149 × 77,909.

Do not upload or select a CF2 testing matrix for this experiment.

## Open and run the notebook

1. Open [Google Colab](https://colab.research.google.com/) and use **File → Upload notebook** to open `teacher_a_final_optimization_colab.ipynb` from this folder.
2. In Colab, select **Runtime → Change runtime type → T4 GPU** (or another available GPU runtime), then save the runtime setting.
3. Run the first cells in order. They mount Drive, locate the current source and the training file, verify the exact SHA-256 and dimensions, and report the actual CUDA GPU model.
4. Confirm the CUDA preflight succeeds and inspect the printed GPU model. The setup cells do not train.
5. Review the persistent Drive run directory printed by the preparation cell. Only then run **Start or resume training**.

Outputs are written directly into the discovered project tree on Drive, under `experiments/results/final_teacher_a_optimization_colab_<UTC timestamp>/`. Each epoch saves a latest full-state checkpoint and flushed log/history updates. Restarting the notebook reuses the one incomplete run, resumes from the latest checkpoint, and skips seeds whose required outputs are already complete. It refuses to create duplicate completed runs automatically.

The interrupted local seed-42 checkpoint is not transferred. All three seeds start from their initial states. The approved architecture, audited split, class weights, optimizer, scheduler, batch size, clipping and stopping configuration remain fixed. Target row 145's named horizon and stock/day boundaries remain unresolved; the experiment is exploratory.

## Kaggle status

The Kaggle CLI exposes no kernel-cancel operation. Its `delete` operation would remove the kernel and its preserved notebook, so the queued version 4 kernel was not deleted. The 20-minute monitoring automation has been stopped; no further Kaggle job was launched.
