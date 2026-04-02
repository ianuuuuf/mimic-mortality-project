import json
from pathlib import Path
import pandas as pd

from torch.utils.data import Subset

from pyhealth.datasets import MIMIC4Dataset, split_by_patient, get_dataloader
from pyhealth.tasks.mortality_prediction import mortality_prediction_mimic4_fn
from pyhealth.models.retain import RETAIN
from pyhealth.trainer import Trainer

# =========================
# 1. Paths
# =========================
ROOT = "/users/PAS3290/ianuuuuf/mimiv4"
EXP_DIR = Path("/users/PAS3290/ianuuuuf/mimiv4_experiments")
EXP_DIR.mkdir(parents=True, exist_ok=True)

# =========================
# 2. Load dataset
# =========================
print("Loading MIMIC-IV dataset...")

dataset = MIMIC4Dataset(
    root=ROOT,
    tables=[
        "diagnoses_icd",
        "procedures_icd",
        "prescriptions",
    ],
)

print("Dataset loaded.")

# =========================
# 3. Set task
# =========================
print("Setting task: mortality_prediction_mimic4_fn")

sample_dataset = dataset.set_task(mortality_prediction_mimic4_fn)

samples = sample_dataset.samples
print(f"Total samples generated: {len(samples)}")
print("First sample keys:", list(samples[0].keys()))

# =========================
# 4. Cohort statistics
# =========================
patient_ids = [s["patient_id"] for s in samples]
visit_ids = [s["visit_id"] for s in samples]
labels = [s["label"] for s in samples]

stats = {
    "num_samples": len(samples),
    "num_patients": len(set(patient_ids)),
    "num_visits": len(set(visit_ids)),
    "label_counts": pd.Series(labels).value_counts().to_dict(),
    "label_ratio": pd.Series(labels).value_counts(normalize=True).to_dict(),
}

print("\nCohort statistics:")
print(json.dumps(stats, indent=2))

# =========================
# 5. Split dataset
# =========================
print("\nSplitting dataset by patient...")
train_dataset, val_dataset, test_dataset = split_by_patient(
    sample_dataset, [0.7, 0.1, 0.2]
)

print(f"Train size: {len(train_dataset)}")
print(f"Val size:   {len(val_dataset)}")
print(f"Test size:  {len(test_dataset)}")

train_dataset = Subset(train_dataset.dataset, train_dataset.indices[:2000])
val_dataset = Subset(val_dataset.dataset, val_dataset.indices[:500])
test_dataset = Subset(test_dataset.dataset, test_dataset.indices[:500])

print("\nAfter reduction:")
print(f"Train size: {len(train_dataset)}")
print(f"Val size:   {len(val_dataset)}")
print(f"Test size:  {len(test_dataset)}")


# =========================
# 6. Baseline model
# =========================
print("\nTraining baseline model: RETAIN")

model = RETAIN(
    dataset=sample_dataset,
    feature_keys=["conditions", "procedures", "drugs"],
    label_key="label",
    mode="binary",
)

trainer = Trainer(model=model)

trainer.train(
    train_dataloader=get_dataloader(train_dataset, batch_size=64, shuffle=True),
    val_dataloader=get_dataloader(val_dataset, batch_size=64, shuffle=False),
    epochs=1,
)

print("\nEvaluating on test set...")
metrics = trainer.evaluate(
    get_dataloader(test_dataset, batch_size=64, shuffle=False)
)

print("\nBaseline results:")
print(metrics)

# =========================
# 7. Save results
# =========================
results = {
    "task": "mortality_prediction_mimic4_fn",
    "target_label": "label",
    "features": ["conditions", "procedures", "drugs"],
    "time_window": "as defined by the built-in PyHealth task function",
    "cohort_stats": stats,
    "baseline_model": "RETAIN",
    "metrics": metrics,
}

with open(EXP_DIR / "results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nSaved results to: {EXP_DIR}")