"""Save and load MCTS traces."""

from __future__ import annotations

import json
from pathlib import Path


def save_mcts_traces(
    traces: dict[str, list],
    output_dir: str | Path,
) -> None:
    """Save MCTS traces to JSON for later use."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    serializable = {}
    for pid, traj_list in traces.items():
        serializable[pid] = [
            {
                "problem": t.problem,
                "steps": t.steps,
                "codes": t.codes,
                "final_answer": t.final_answer,
                "is_correct": t.is_correct,
                "q_values": t.q_values,
                "visit_counts": t.visit_counts,
                "avg_q_value": t.avg_q_value,
                "trajectory_text": t.trajectory_text,
            }
            for t in traj_list
        ]

    with open(output_dir / "traces.json", "w") as f:
        json.dump(serializable, f, indent=2)


def load_mcts_traces(traces_dir: str | Path) -> dict[str, list[dict]]:
    """Load saved MCTS traces from JSON."""
    traces_path = Path(traces_dir) / "traces.json"
    with open(traces_path) as f:
        return json.load(f)
