"""Phase 0/1 evaluation protocol. The training monitors remain dense and independent."""
from core.continual_metrics import continual_metrics


def targets(seen, total):
    if not 0 < len(seen) <= total:
        raise ValueError("invalid number of observed tasks")
    return seen if len(seen) == total else seen[-1:]


def summarize(metrics, diagonal, *, final):
    scores = {row["segment_id"]: row["accuracy"]
              for row in metrics["extra"]["per_segment_accuracy"]}
    if set(scores) != (set(diagonal) if final else {next(reversed(diagonal))}):
        raise ValueError("incomplete diagonal or final evaluation")
    metrics.update(continual_metrics(scores, diagonal, list(diagonal)))
    metrics["coverage"] = "final" if final else "diagonal"
    metrics["evaluated_tasks"] = len(scores)
    metrics["num_seen_segments"] = len(diagonal)
    # Intermediate peaks are unobserved. Never report these as v3 peak forgetting.
    old = list(diagonal)[:-1]
    metrics["diagonal_drop"] = (
        sum(max(0., diagonal[k] - scores[k]) for k in old) / len(old) if final and old else None
    )
    for key in ("forgetting", "task_aware_forgetting"):
        metrics[key] = None
        metrics["extra"].pop(key + "_by_segment", None)
    if not final:
        for key in ("seen_avg_score", "seen_avg_task_aware_score"):
            metrics[key] = None
    for key in ("anytime_score", "anytime_task_aware_score"):
        metrics["extra"].pop(key, None)
