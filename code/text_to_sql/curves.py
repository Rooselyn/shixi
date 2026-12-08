import csv
import io
import json
from pathlib import Path

from .common import write_text


def export_training_curves(run_dir):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    run_dir = Path(run_dir)
    state_path = run_dir / "trainer_state.json"
    with state_path.open(encoding="utf-8") as file:
        history = [row for row in json.load(file)["log_history"] if "step" in row and "loss" in row]
    if not history:
        raise ValueError(f"No per-step training loss in {state_path}")

    columns = ["step", "loss"] + sorted({key for row in history for key in row} - {"step", "loss"})
    table = io.StringIO(newline="")
    writer = csv.DictWriter(table, columns)
    writer.writeheader()
    writer.writerows(history)
    history_path = run_dir / "training_history.csv"
    write_text(history_path, table.getvalue())

    panels = [
        ("loss", "Training loss"),
        ("grad_norm", "Gradient norm"),
        ("reward", "Mean reward"),
        ("sqlite/zero_variance_fraction", "Zero-variance group fraction"),
        ("dapo/attempted_groups", "Rollout groups attempted"),
        ("dapo/attempted_unique_samples", "Cumulative distinct prompts attempted"),
        ("dapo/truncated_group_fraction", "Truncated group fraction"),
    ]
    panels = [(field, label) for field, label in panels if field in columns]
    figure = Figure(figsize=(8, 2.25 * len(panels) + 0.45), layout="constrained")
    axes = figure.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
    steps = [row["step"] for row in history]
    for axis, (field, label) in zip(axes, panels, strict=True):
        axis.plot(steps, [row.get(field) for row in history], color="#17579b", marker=".", linewidth=1.4)
        axis.set_ylabel(label)
        axis.grid(alpha=0.22)
    axes[-1].set_xlabel("Optimizer step")
    axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
    figure.suptitle(run_dir.name)
    curves_path = run_dir / "training_curves.png"
    figure.savefig(curves_path, backend="agg", dpi=150)
    return {"history": str(history_path), "curves": str(curves_path), "logged_steps": len(history)}
