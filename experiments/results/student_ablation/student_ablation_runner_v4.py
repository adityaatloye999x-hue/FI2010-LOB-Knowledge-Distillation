"""Controlled, resumable FI-2010 Student ablation runner.

The runner makes isolated variants of the previously executed trainer, changing
only alpha/temperature and the output location. S1 is loaded from its completed
artifacts and never retrained. The live frozen Teacher is verified by the
trainer against its recorded SHA-256 before every run.
"""
from __future__ import annotations

import json
import os
import csv
import hashlib
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "experiments/results/first_student_distillation/run_20261221T075601.178670Z/student_training_source.py"
S1 = ROOT / "experiments/results/first_student_distillation/run_20261221T075601.178670Z"
OUT = ROOT / "experiments/results/student_ablation"
EXPERIMENTS = [("S0", None, 1.0), ("S1", 4.0, 0.5), ("S2", 2.0, 0.5), ("S3", 4.0, 0.2), ("S4", 4.0, 0.8)]


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_variant() -> Path:
    original = SOURCE.read_text(encoding="utf-8")
    text = original
    replacements = [
        ('temperature: float = 4.0', 'temperature: float = float(os.environ["ABLATION_TEMPERATURE"])'),
        ('alpha: float = 0.5', 'alpha: float = float(os.environ["ABLATION_ALPHA"])'),
    ]
    for old, new in replacements:
        if old not in text:
            raise RuntimeError(f"Trainer source changed; missing expected fragment: {old}")
        text = text.replace(old, new, 1)

    old_data_path = '    data_path = Path(full_config["data"]["path"])\n    split_config = full_config["split"]\n'
    new_data_path = '''    data_path = Path(full_config["data"]["path"])
    if not data_path.is_file():
        candidates = [
            PROJECT_ROOT / "kaggle_upload/dataset/Train_Dst_NoAuction_ZScore_CF_2.txt",
            PROJECT_ROOT / "data/raw/Train_Dst_NoAuction_ZScore_CF_2.txt",
        ]
        matching = [candidate for candidate in candidates
                    if candidate.is_file() and sha256_file(candidate) == EXPECTED_DATA_SHA256]
        if len(matching) != 1:
            raise FileNotFoundError("Could not find exactly one local training matrix matching the approved SHA-256")
        data_path = matching[0]
    split_config = full_config["split"]
'''
    if old_data_path not in text:
        raise RuntimeError("Could not locate frozen Teacher dataset path block")
    text = text.replace(old_data_path, new_data_path, 1)

    # Use identical Teacher construction/loading before Student initialization
    # for every variant so seed 42 produces the same Student initialization.
    # S0 skips every Teacher forward call and only verifies Teacher immutability.
    start = text.index("    teacher_config_fields = {item.name for item in fields(TeacherAConfig)}")
    end = text.index("    student = StudentA(student_config).to(device)", start)
    teacher_setup = text[start:end]
    text = text[:start] + teacher_setup + text[end:]

    old_probe = '''    sample_x, sample_y = next(iter(train_loader))\n    with torch.inference_mode():\n        teacher_probe = teacher(sample_x[:2].to(device))\n        student_probe = student(sample_x[:2].to(device))\n    if teacher_probe.shape != (2, 3) or student_probe.shape != (2, 3):\n        raise RuntimeError(f"Teacher/Student logit compatibility failed: {teacher_probe.shape}, {student_probe.shape}")\n    if not torch.isfinite(teacher_probe).all() or not torch.isfinite(student_probe).all():\n        raise RuntimeError("Teacher or Student produced non-finite probe logits")\n    del sample_x, sample_y, teacher_probe, student_probe\n\n'''
    new_probe = '''    sample_x, sample_y = next(iter(train_loader))\n    with torch.inference_mode():\n        student_probe = student(sample_x[:2].to(device))\n        if teacher is not None:\n            teacher_probe = teacher(sample_x[:2].to(device))\n            if teacher_probe.shape != student_probe.shape or not torch.isfinite(teacher_probe).all():\n                raise RuntimeError("Teacher/Student logit compatibility failed")\n    if student_probe.shape != (2, 3) or not torch.isfinite(student_probe).all():\n        raise RuntimeError("Student produced invalid probe logits")\n    del sample_x, sample_y, student_probe\n    if teacher is not None:\n        del teacher_probe\n\n'''
    new_probe = new_probe.replace("if teacher is not None:", "if distill_config.alpha < 1.0:")
    if old_probe not in text:
        raise RuntimeError("Could not locate trainer probe block")
    text = text.replace(old_probe, new_probe, 1)

    old_eval = '''    teacher_metrics, validation_labels, teacher_logits, teacher_probs = evaluate(teacher, val_loader, device)\n    teacher_metrics["parameter_count"] = int(teacher_params)\n    teacher_metrics["checkpoint_sha256"] = teacher_context["checkpoint_hash"]\n    np.savez_compressed(\n        run_dir / "teacher_validation_outputs.npz",\n        labels=validation_labels,\n        endpoints=prepared.validation.endpoints,\n        logits=teacher_logits,\n        probabilities=teacher_probs,\n        predictions=teacher_logits.argmax(axis=1).astype(np.int64),\n    )\n    write_json(run_dir / "teacher_metrics.json", teacher_metrics)\n\n'''
    new_eval = '''    if teacher is not None:\n        teacher_metrics, validation_labels, teacher_logits, teacher_probs = evaluate(teacher, val_loader, device)\n        teacher_metrics["parameter_count"] = int(teacher_params)\n        teacher_metrics["checkpoint_sha256"] = teacher_context["checkpoint_hash"]\n        np.savez_compressed(run_dir / "teacher_validation_outputs.npz", labels=validation_labels,\n                            endpoints=prepared.validation.endpoints, logits=teacher_logits,\n                            probabilities=teacher_probs, predictions=teacher_logits.argmax(axis=1).astype(np.int64))\n        write_json(run_dir / "teacher_metrics.json", teacher_metrics)\n    else:\n        cache_dir = PROJECT_ROOT / "experiments/results/first_student_distillation/run_20261221T075601.178670Z"\n        with np.load(cache_dir / "teacher_validation_outputs.npz", allow_pickle=False) as cached:\n            validation_labels = cached["labels"].copy()\n            if not np.array_equal(cached["endpoints"], prepared.validation.endpoints):\n                raise RuntimeError("Cached Teacher validation endpoints do not align")\n        teacher_metrics = dict(teacher_context["teacher_metrics"])\n        teacher_metrics["parameter_count"] = int(teacher_params)\n\n'''
    new_eval = new_eval.replace("if teacher is not None:", "if distill_config.alpha < 1.0:")
    new_eval = new_eval.replace(
        '            validation_labels = cached["labels"].copy()\n',
        '            validation_labels = cached["labels"].copy()\n'
        '            teacher_logits = cached["logits"].astype(np.float32, copy=True)\n'
        '            teacher_probs = cached["probabilities"].astype(np.float32, copy=True)\n'
        '            if teacher_logits.shape != (len(validation_labels), 3) or not np.isfinite(teacher_logits).all():\n'
        '                raise RuntimeError("Cached Teacher validation logits are invalid")\n'
        '            if teacher_probs.shape != teacher_logits.shape or not np.isfinite(teacher_probs).all():\n'
        '                raise RuntimeError("Cached Teacher validation probabilities are invalid")\n',
        1,
    )
    new_eval = new_eval.replace(
        '        teacher_metrics = dict(teacher_context["teacher_metrics"])\n'
        '        teacher_metrics["parameter_count"] = int(teacher_params)\n',
        '        teacher_metrics = dict(teacher_context["teacher_metrics"])\n'
        '        teacher_metrics.setdefault("accuracy", teacher_metrics.get("validation_accuracy"))\n'
        '        teacher_metrics.setdefault("macro_f1", teacher_metrics.get("best_validation_macro_f1"))\n'
        '        teacher_metrics.setdefault("cross_entropy_loss", teacher_metrics.get("validation_loss_at_selected_checkpoint"))\n'
        '        if any(teacher_metrics.get(key) is None for key in ("accuracy", "macro_f1", "weighted_f1", "per_class")):\n'
        '            raise RuntimeError("Frozen Teacher metrics are missing fields needed for the comparison")\n'
        '        teacher_metrics["parameter_count"] = int(teacher_params)\n',
        1,
    )
    if old_eval not in text:
        raise RuntimeError("Could not locate trainer Teacher evaluation block")
    text = text.replace(old_eval, new_eval, 1)

    resume_loop = '    for epoch in range(start_epoch, distill_config.maximum_epochs + 1):\n'
    resumable_loop = (
        '    epoch_range = (range(start_epoch, distill_config.maximum_epochs + 1)\n'
        '                   if stale < distill_config.early_stopping_patience else ())\n'
        '    for epoch in epoch_range:\n'
    )
    if resume_loop not in text:
        raise RuntimeError("Could not locate trainer epoch loop for early-stop-safe resume")
    text = text.replace(resume_loop, resumable_loop, 1)

    old_final_save = '''    torch.save({\n        "student_state_dict": student.state_dict(), "epoch": history[-1]["epoch"],\n        "best_epoch": best_epoch, "best_validation_macro_f1": best_f1,\n        "teacher_checkpoint_sha256": teacher_context["checkpoint_hash"],\n    }, run_dir / "final_checkpoint.pt")\n'''
    new_final_save = '''    final_checkpoint_path = run_dir / "final_checkpoint.pt"\n    final_checkpoint_payload = {\n        "student_state_dict": student.state_dict(), "epoch": history[-1]["epoch"],\n        "best_epoch": best_epoch, "best_validation_macro_f1": best_f1,\n        "teacher_checkpoint_sha256": teacher_context["checkpoint_hash"],\n    }\n    if final_checkpoint_path.is_file():\n        existing_final = torch.load(final_checkpoint_path, map_location="cpu", weights_only=False)\n        existing_state = existing_final.get("student_state_dict", {})\n        current_state = final_checkpoint_payload["student_state_dict"]\n        if (existing_final.get("best_epoch") != best_epoch\n                or existing_final.get("teacher_checkpoint_sha256") != teacher_context["checkpoint_hash"]\n                or existing_state.keys() != current_state.keys()\n                or any(not torch.equal(existing_state[name], current_state[name].detach().cpu()) for name in current_state)):\n            raise RuntimeError("Existing final checkpoint differs from the verified best checkpoint; refusing overwrite")\n    else:\n        torch.save(final_checkpoint_payload, final_checkpoint_path)\n'''
    if old_final_save not in text:
        raise RuntimeError("Could not locate final checkpoint save block")
    text = text.replace(old_final_save, new_final_save, 1)

    old_config_compare = '''        for key in ("teacher_architecture", "student_architecture", "distillation", "class_order", "source_hashes", "data", "partition"):
            if saved.get(key) != full_run_config.get(key):
                raise RuntimeError(f"Existing run configuration differs in {key}; refusing resume")
'''
    new_config_compare = '''        for key in ("teacher_architecture", "student_architecture", "distillation", "class_order", "source_hashes", "data", "partition"):
            saved_value = json.dumps(saved.get(key), sort_keys=True)
            current_value = json.dumps(full_run_config.get(key), sort_keys=True)
            if saved_value != current_value:
                raise RuntimeError(f"Existing run configuration differs in {key}; refusing resume")
'''
    if old_config_compare not in text:
        raise RuntimeError("Could not locate resume configuration comparison block")
    text = text.replace(old_config_compare, new_config_compare, 1)

    cache_code = '''    teacher_training_logits = None
    if teacher is not None:
        cache_path = PROJECT_ROOT / "experiments/results/student_ablation/teacher_training_logits.npz"
        expected_endpoints = prepared.train.endpoints.astype(np.int64, copy=True)
        split_hash = sha256_file(teacher_context["split_path"])
        if cache_path.is_file():
            with np.load(cache_path, allow_pickle=False) as cache:
                if str(cache["teacher_checkpoint_sha256"].item()) != teacher_context["checkpoint_hash"]:
                    raise RuntimeError("Teacher logit cache checkpoint hash mismatch")
                if str(cache["split_indices_sha256"].item()) != split_hash:
                    raise RuntimeError("Teacher logit cache split hash mismatch")
                if not np.array_equal(cache["endpoints"], expected_endpoints):
                    raise RuntimeError("Teacher logit cache training endpoint alignment mismatch")
                teacher_training_logits = cache["logits"].astype(np.float32, copy=True)
        else:
            cached_parts = []
            with torch.inference_mode():
                for cache_x, _ in train_loader:
                    cache_logits = teacher(cache_x.to(device)).cpu().numpy().astype(np.float32)
                    if cache_logits.shape != (len(cache_x), 3) or not np.isfinite(cache_logits).all():
                        raise RuntimeError("Invalid Teacher logits while building training cache")
                    cached_parts.append(cache_logits)
            teacher_training_logits = np.concatenate(cached_parts, axis=0)
            if teacher_training_logits.shape != (len(prepared.train), 3):
                raise RuntimeError("Teacher cache length differs from training examples")
            temporary_cache = cache_path.with_name(cache_path.name + ".partial.npz")
            if temporary_cache.exists():
                raise RuntimeError("Partial Teacher cache exists; preserve it and inspect before retry")
            np.savez_compressed(temporary_cache, endpoints=expected_endpoints, logits=teacher_training_logits,
                                teacher_checkpoint_sha256=np.asarray(teacher_context["checkpoint_hash"]),
                                split_indices_sha256=np.asarray(split_hash))
            if cache_path.exists():
                raise RuntimeError("Teacher cache appeared during initialization; refusing overwrite")
            temporary_cache.replace(cache_path)
        if teacher_training_logits.shape != (len(prepared.train), 3) or not np.isfinite(teacher_training_logits).all():
            raise RuntimeError("Teacher training cache has invalid dimensions or values")
        probe_x, _ = next(iter(train_loader))
        with torch.inference_mode():
            direct_probe = teacher(probe_x.to(device)).cpu().numpy()
        if not np.allclose(direct_probe, teacher_training_logits[:len(probe_x)], rtol=1e-6, atol=1e-6):
            raise RuntimeError("Cached Teacher logits fail direct numerical equivalence check")

'''
    cache_code = cache_code.replace("if teacher is not None:", "if distill_config.alpha < 1.0:")
    marker = '    sample_x, sample_y = next(iter(train_loader))\n'
    if marker not in text:
        raise RuntimeError("Could not locate training loader probe insertion point")
    text = text.replace(marker, cache_code + marker, 1)



    old_forward = '''            with torch.inference_mode():\n                teacher_batch_logits = teacher(x_device)\n            optimizer.zero_grad(set_to_none=True)\n            student_batch_logits = student(x_device)\n            if teacher_batch_logits.shape != student_batch_logits.shape or student_batch_logits.shape != (len(labels), 3):\n                raise RuntimeError("Teacher/Student batch logits are not aligned")\n            if not torch.isfinite(teacher_batch_logits).all() or not torch.isfinite(student_batch_logits).all():\n                raise RuntimeError("Non-finite Teacher or Student logits during training")\n            ce_loss = criterion(student_batch_logits, y_device)\n            kd_loss = F.kl_div(\n                F.log_softmax(student_batch_logits / distill_config.temperature, dim=1),\n                F.softmax(teacher_batch_logits / distill_config.temperature, dim=1),\n                reduction="batchmean",\n            )\n'''
    new_forward = '''            teacher_batch_logits = None\n            if teacher is not None:\n                with torch.inference_mode():\n                    cache_start = train_cache_cursor\n                train_cache_cursor += len(labels)\n                teacher_batch_logits = torch.from_numpy(teacher_training_logits[cache_start:train_cache_cursor]).to(device)\n                if teacher_batch_logits.shape != (len(labels), 3):\n                    raise RuntimeError(\"Cached Teacher batch does not align with current training batch\")\n            optimizer.zero_grad(set_to_none=True)\n            student_batch_logits = student(x_device)\n            if student_batch_logits.shape != (len(labels), 3) or not torch.isfinite(student_batch_logits).all():\n                raise RuntimeError("Invalid Student logits during training")\n            ce_loss = criterion(student_batch_logits, y_device)\n            if teacher_batch_logits is None:\n                kd_loss = student_batch_logits.new_zeros(())\n            else:\n                if teacher_batch_logits.shape != student_batch_logits.shape or not torch.isfinite(teacher_batch_logits).all():\n                    raise RuntimeError("Teacher/Student batch logits are not aligned")\n                kd_loss = F.kl_div(F.log_softmax(student_batch_logits / distill_config.temperature, dim=1),\n                                   F.softmax(teacher_batch_logits / distill_config.temperature, dim=1),\n                                   reduction="batchmean")\n'''
    new_forward = new_forward.replace("if teacher is not None:", "if distill_config.alpha < 1.0:")
    if old_forward not in text:
        raise RuntimeError("Could not locate trainer training forward block")
    text = text.replace(old_forward, new_forward, 1)
    loop_anchor = "        train_count = 0\n        for x, labels in train_loader:\n"
    loop_replacement = "        train_count = 0\n        train_cache_cursor = 0\n        for x, labels in train_loader:\n"
    if loop_anchor not in text:
        raise RuntimeError("Could not locate epoch cache cursor initialization")
    text = text.replace(loop_anchor, loop_replacement, 1)
    count_anchor = "        train_y = np.concatenate(train_labels)\n"
    count_replacement = (
        "        if distill_config.alpha < 1.0 and train_cache_cursor != len(prepared.train):\n"
        "            raise RuntimeError(\"Teacher cache was not consumed exactly once in chronological order\")\n"
        + count_anchor
    )
    if count_anchor not in text:
        raise RuntimeError("Could not locate epoch cache cursor validation")
    text = text.replace(count_anchor, count_replacement, 1)

    old_hash = '''    teacher_hash_after = model_state_hash(teacher)\n    if teacher_hash_after != teacher_hash_before:\n        raise RuntimeError("Teacher weights changed during Student training")\n    if any(parameter.grad is not None for parameter in teacher.parameters()):\n        raise RuntimeError("Teacher received gradients during Student training")\n'''
    new_hash = '''    if teacher is not None:\n        teacher_hash_after = model_state_hash(teacher)\n        if teacher_hash_after != teacher_hash_before:\n            raise RuntimeError("Frozen Teacher parameters changed during Student training")\n        if any(parameter.grad is not None for parameter in teacher.parameters()):\n            raise RuntimeError("Frozen Teacher unexpectedly received gradients")\n    elif sha256_file(teacher_context["checkpoint_path"]) != teacher_context["checkpoint_hash"]:\n        raise RuntimeError("Frozen Teacher checkpoint hash changed during supervised Student training")\n'''
    new_hash = new_hash.replace(
        '        if any(parameter.grad is not None for parameter in teacher.parameters()):\n            raise RuntimeError("Frozen Teacher unexpectedly received gradients")\n',
        '        if any(parameter.grad is not None for parameter in teacher.parameters()):\n            raise RuntimeError("Frozen Teacher unexpectedly received gradients")\n'
        '        if sha256_file(teacher_context["checkpoint_path"]) != teacher_context["checkpoint_hash"]:\n'
        '            raise RuntimeError("Frozen Teacher checkpoint hash changed during Student training")\n',
    )
    if old_hash not in text:
        raise RuntimeError("Could not locate trainer Teacher integrity block")
    text = text.replace(old_hash, new_hash, 1)

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    output = OUT / f"student_ablation_trainer_{digest}.py"
    if output.exists():
        if output.read_text(encoding="utf-8") != text:
            raise RuntimeError("Versioned generated trainer path contains different source")
    else:
        output.write_text(text, encoding="utf-8")
    return output


def completed_record(run_dir: Path, exp_id: str, temperature: float | None, alpha: float) -> dict:
    status = read_json(run_dir / "experiment_status.json")
    metrics = read_json(run_dir / "student_metrics.json")
    config = read_json(run_dir / "configuration.json")
    if status.get("status") != "completed" or status.get("cf2_test_data_accessed") is not False:
        raise RuntimeError(f"Experiment {exp_id} is not a verified completed run")
    if metrics.get("parameter_count") != 59923:
        raise RuntimeError(f"Experiment {exp_id} changed Student parameter count")
    distill = config["distillation"]
    if distill.get("alpha") != alpha or (temperature is not None and distill.get("temperature") != temperature):
        raise RuntimeError(f"Experiment {exp_id} configuration mismatch")
    return {"id": exp_id, "temperature": temperature, "alpha": alpha,
            "run_dir": str(run_dir), "metrics": metrics, "status": status}


def write_outputs(records: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    teacher = read_json(S1 / "teacher_metrics.json")
    baseline = next(record["metrics"]["macro_f1"] for record in records if record["id"] == "S0")
    rows = []
    for record in records:
        metrics = record["metrics"]
        row = {
            "experiment_id": record["id"], "temperature": record["temperature"], "alpha": record["alpha"],
            "parameter_count": metrics["parameter_count"], "best_epoch": metrics["best_epoch"],
            "macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
            "weighted_f1": metrics["weighted_f1"], "validation_loss": metrics["cross_entropy_loss"],
            "training_seconds": metrics["training_seconds"],
            "macro_f1_retention_teacher": metrics["macro_f1"] / teacher["macro_f1"],
            "macro_f1_improvement_vs_s0": metrics["macro_f1"] - baseline,
        }
        for cls in ("Up", "Stationary", "Down"):
            for metric in ("precision", "recall", "f1-score"):
                source_metric = "f1" if metric == "f1-score" else metric
                row[f"{cls}_{metric.replace('-', '_')}"] = metrics["per_class"][cls][source_metric]
        rows.append(row)
    with (OUT / "student_ablation_comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "student_ablation_comparison.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    ids = [row["experiment_id"] for row in rows]
    for filename, key, title, ylabel in (
        ("macro_f1_comparison.png", "macro_f1", "Validation macro-F1", "Macro-F1"),
        ("accuracy_comparison.png", "accuracy", "Validation accuracy", "Accuracy"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(ids, [row[key] for row in rows])
        ax.set(title=title, ylabel=ylabel, ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(OUT / filename, dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.24
    x = list(range(len(rows)))
    for offset, cls in enumerate(("Up", "Stationary", "Down")):
        ax.bar([v + (offset - 1) * width for v in x], [row[f"{cls}_recall"] for row in rows], width, label=cls)
    ax.set_xticks(x, ids)
    ax.set(title="Per-class validation recall", ylabel="Recall", ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "per_class_recall_comparison.png", dpi=160)
    plt.close(fig)
    fig, (ax_metrics, ax_validation_loss) = plt.subplots(1, 2, figsize=(12, 4.5))
    for record in records:
        hist_path = Path(record["run_dir"]) / "training_history.csv"
        with hist_path.open(newline="", encoding="utf-8") as stream:
            history = list(csv.DictReader(stream))
        epochs = [int(item["epoch"]) for item in history]
        ax_metrics.plot(epochs, [float(item["train_macro_f1"]) for item in history],
                        linestyle="--", alpha=0.75, label=f"{record['id']} train")
        ax_metrics.plot(epochs, [float(item["validation_macro_f1"]) for item in history],
                        label=f"{record['id']} validation")
        ax_validation_loss.plot(epochs, [float(item["validation_loss"]) for item in history],
                                label=record["id"])
    ax_metrics.set(title="Training and validation macro-F1", xlabel="Epoch", ylabel="Macro-F1")
    ax_metrics.legend(ncol=2, fontsize=8)
    ax_validation_loss.set(title="Validation cross-entropy", xlabel="Epoch", ylabel="Loss")
    ax_validation_loss.legend()
    fig.tight_layout()
    fig.savefig(OUT / "training_curves_comparison.png", dpi=160)
    plt.close(fig)

    overfit_gaps = []
    for record in records:
        hist_path = Path(record["run_dir"]) / "training_history.csv"
        with hist_path.open(newline="", encoding="utf-8") as stream:
            history = list(csv.DictReader(stream))
        selected = next(item for item in history if int(item["epoch"]) == record["metrics"]["best_epoch"])
        gap = float(selected["train_macro_f1"]) - float(selected["validation_macro_f1"])
        overfit_gaps.append(f"- **{record['id']}**: {gap:+.4f} training-minus-validation macro-F1 at its selected epoch.")

    stationary_shares = []
    for record in records:
        matrix = record["metrics"]["confusion_matrix"]
        total = sum(sum(int(value) for value in row) for row in matrix)
        actual_share = sum(int(value) for value in matrix[1]) / total
        predicted_share = sum(int(matrix[row][1]) for row in range(len(matrix))) / total
        stationary_shares.append(
            f"- **{record['id']}**: predicted Stationary {predicted_share:.2%}; actual Stationary {actual_share:.2%}."
        )

    best = max(rows, key=lambda row: row["macro_f1"])
    lines = ["# FI-2010 Controlled Student Ablation", "", "## Results", "",
             "All results use one seed (42) and the same existing exploratory validation partition. These are single-seed exploratory findings, not statistically robust estimates.", "",
             "| ID | T | Alpha | Parameters | Best epoch | Macro-F1 | Accuracy | Weighted F1 | Val CE | Duration (s) | Teacher macro-F1 retained | Macro-F1 vs S0 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['experiment_id']} | {row['temperature'] if row['temperature'] is not None else '—'} | {row['alpha']:.1f} | {row['parameter_count']:,} | {row['best_epoch']} | {row['macro_f1']:.6f} | {row['accuracy']:.6f} | {row['weighted_f1']:.6f} | {row['validation_loss']:.6f} | {row['training_seconds']:.2f} | {row['macro_f1_retention_teacher']:.4f} | {row['macro_f1_improvement_vs_s0']:+.6f} |")
    lines += ["", "## Class-wise validation metrics", "", "Precision, recall, and F1 (class order Up, Stationary, Down):", ""]
    for row in rows:
        lines.append(f"- **{row['experiment_id']}**: " + "; ".join(f"{cls} P/R/F1={row[f'{cls}_precision']:.4f}/{row[f'{cls}_recall']:.4f}/{row[f'{cls}_f1_score']:.4f}" for cls in ("Up", "Stationary", "Down")))
    lines += ["", "## Selection", "", f"The highest validation macro-F1 is **{best['experiment_id']}** ({best['macro_f1']:.6f}, epoch {best['best_epoch']}). This is a provisional single-seed checkpoint candidate; it does not establish generalization across seeds.", "",
              "## Stationary prediction share", "", "Shares below are computed directly from each saved validation confusion matrix:", "", *stationary_shares, "",
              "## Overfitting signal", "", "Training-minus-validation macro-F1 gaps at each selected epoch are descriptive only:", "", *overfit_gaps, "",
              "## Runtime environment", "", "S0 used the local NVIDIA RTX 4060 Laptop GPU with PyTorch 2.14.1+cu130, CUDA 13.0, and cuDNN disabled. S2-S4 used the same GPU and software stack with cuDNN enabled by the runtime default. The completed S1 run did not persist its hardware/software environment, so it cannot be verified retrospectively. This backend difference is a runtime deviation; the Student architecture, seed, partition, optimizer, learning rate, batch size, loss convention, and selection procedure stayed fixed.", "",
              "## Controls and limitations", "", "- S1 reuses the existing completed T=4, alpha=0.5 run and is not retrained. S0 uses alpha=1 and the transformed trainer makes no Teacher forward calls; it retains Teacher file hash checks and reads cached validation labels/metrics only for alignment/reporting.",
              "- KD variants use the same frozen Teacher checkpoint, architecture, seed, preprocessing, endpoint split, optimizer and training schedule as the completed Student. Student parameter count remains 59,923.",
              "- The saved trainer uses unweighted cross-entropy and no scheduler. Those are the actual inherited settings; no class weights or scheduler were introduced because that would confound the requested alpha/temperature ablation.",
              "- CF2 test data is not accessed. Target row 145 horizon mapping is unresolved. Candidate segment boundaries are inferred and not verified stock/day boundaries; validation is exploratory and not day-aware.",
              "- A single seed cannot support statistically robust claims. No threshold tuning, ONNX export, C++ benchmarking, or latency claim is included.", "",
              "## Artifacts", "", "The per-experiment directories contain checkpoints, histories, validation logits/probabilities/predictions, confusion matrices, classification reports, metrics, and configurations. Aggregate plots are `macro_f1_comparison.png`, `accuracy_comparison.png`, `per_class_recall_comparison.png`, and `training_curves_comparison.png`.", ""]
    (OUT / "STUDENT_ABLATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "ablation_manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
    else:
        manifest = {"status": "initialized", "experiments": {}, "cf2_test_data_accessed": False}
    manifest["status"] = "running"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    variant = prepare_variant()
    records = []
    for exp_id, temperature, alpha in EXPERIMENTS:
        if exp_id == "S1":
            records.append(completed_record(S1, exp_id, temperature, alpha))
            continue
        run_dir = OUT / exp_id
        previous = manifest.get("experiments", {}).get(exp_id, {})
        previous_dir = previous.get("run_dir")
        if previous_dir:
            candidate = Path(previous_dir)
            if (candidate / "latest_checkpoint.pt").is_file():
                run_dir = candidate
        status_path = run_dir / "experiment_status.json"
        if status_path.exists() and read_json(status_path).get("status") == "completed":
            records.append(completed_record(run_dir, exp_id, temperature, alpha))
            manifest["experiments"][exp_id] = {"status": "completed", "run_dir": str(run_dir)}
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            continue
        if run_dir.exists() and not (run_dir / "latest_checkpoint.pt").is_file() and any(run_dir.iterdir()):
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            run_dir = OUT / f"{exp_id}_recovery_{stamp}"
        env = os.environ.copy()
        env["ABLATION_TEMPERATURE"] = str(temperature if temperature is not None else 4.0)
        env["ABLATION_ALPHA"] = str(alpha)
        env["FI2010_STUDENT_RUN_DIR"] = str(run_dir)
        manifest["experiments"][exp_id] = {"status": "running", "run_dir": str(run_dir),
                                            "temperature": temperature, "alpha": alpha}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        result = subprocess.run([sys.executable, str(variant), "--run-dir", str(run_dir)], env=env)
        if result.returncode:
            manifest["experiments"][exp_id] = {"status": "interrupted_or_failed", "returncode": result.returncode,
                                                "run_dir": str(run_dir)}
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            raise SystemExit(result.returncode)
        records.append(completed_record(run_dir, exp_id, temperature, alpha))
        manifest["experiments"][exp_id] = {"status": "completed", "run_dir": str(run_dir)}
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest["status"] = "completed"
    manifest["experiments"]["S1"] = {"status": "reused_completed", "run_dir": str(S1)}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_outputs(records)
    print("All ablation experiments verified complete.")


if __name__ == "__main__":
    main()
