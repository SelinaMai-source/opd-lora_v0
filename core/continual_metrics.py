"""Strict-accuracy summaries for a single continual-learning trajectory."""
from math import fsum, isclose


def continual_metrics(final_scores, learned_scores, task_order, *, sequential=True):
    """Calculate the three added metrics from the final task scores and diagonal."""
    tasks = list(task_order)
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Missing or duplicate task IDs")
    for scores in (final_scores, learned_scores):
        if not scores.keys() <= set(tasks) or any(not 0 <= s <= 1 for s in scores.values()):
            raise ValueError("Invalid task score")
    if tasks[-1] in final_scores and tasks[-1] in learned_scores and not isclose(
        final_scores[tasks[-1]], learned_scores[tasks[-1]], abs_tol=1e-12
    ):
        raise ValueError("Final-stage accuracy disagrees with the learning diagonal")
    past = tasks[:-1]
    hist = fsum(final_scores[t] for t in past) / len(past) if past and all(t in final_scores for t in past) else None
    learn = fsum(learned_scores[t] for t in tasks) / len(tasks) if sequential and all(t in learned_scores for t in tasks) else None
    bwt = (
        fsum(final_scores[t] - learned_scores[t] for t in past) / len(past)
        if sequential and hist is not None and all(t in learned_scores for t in past) else None
    )
    return {"historical_accuracy": hist, "learning_accuracy": learn, "bwt": bwt}
