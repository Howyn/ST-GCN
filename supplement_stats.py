"""Sequence-paired statistics for the locked NTU60 supplementary runs."""
import numpy as np

from probe_data import CONDITIONS

METHODS = ("frozen", "a", "b", "ab")
METRICS = (*CONDITIONS, "mean_corrupted")


def hits(predictions, labels):
    return {k: np.asarray(p) == np.asarray(labels)[:, None] for k, p in predictions.items()}


def scores(predictions, labels):
    result = {}
    for k, correct in hits(predictions, labels).items():
        pct = 100 * correct.mean(0)
        result[k] = dict(zip(CONDITIONS, pct.tolist()), mean_corrupted=float(pct[1:].mean()))
    return result


def difference(table, left, right):
    return {k: table[left][k] - table[right][k] for k in table[left]}


def seed_stats(tables):
    """Compute sample SD over input perturbations, not independently fitted networks."""
    means, stds = {}, {}
    for name in METHODS:
        values = np.array([[table[name][k] for k in METRICS] for table in tables.values()])
        means[name] = dict(zip(METRICS, values.mean(0).tolist()))
        std = np.where(np.ptp(values, axis=0) == 0, 0.0, values.std(0, ddof=1))
        stds[name] = dict(zip(METRICS, std.tolist()))
    ranks, stable = {}, {}
    for metric in METRICS:
        # Ties share a rank. Compare pairwise differences to avoid rounding ties.
        ranks[metric] = {}
        for seed, table in tables.items():
            ranks[metric][seed] = {
                m: 1 + sum(table[n][metric] - table[m][metric] > 1e-10 for n in METHODS)
                for m in METHODS}
        stable[metric] = all(v == next(iter(ranks[metric].values())) for v in ranks[metric].values())
    return dict(per_seed_pct=tables, mean_pct=means, sample_std_pp=stds, ddof=1,
                ranks=ranks, unchanged=stable)


def paired_bootstrap(predictions, labels, ids, repeats=10000, seed=2026, *, pairs=None):
    """Resample whole rows. Cluster draws retain all rows of each sampled subject."""
    if pairs is None:
        pairs = (("ab", "frozen"), ("ab", "a"), ("ab", "b"), ("a", "reset"))
    correct = hits(predictions, labels)
    delta = np.stack([correct[l].astype(float) - correct[r] for l, r in pairs], axis=1)
    delta = 100 * np.concatenate([delta, delta[:, :, 1:].mean(2, keepdims=True)], axis=2)
    n = len(labels)
    subjects, inverse = np.unique([s[9:12] for s in ids], return_inverse=True)
    if len(subjects) < 2 or any(s[8] != "P" or not s[9:12].isdigit() for s in ids):
        raise ValueError("Expected NTU subject identifiers")
    sums = np.zeros((len(subjects), len(pairs), len(METRICS)))
    np.add.at(sums, inverse, delta)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    # Every column uses the same resampled original sequences, never 3*N views.
    draws = np.empty((repeats, len(pairs), len(METRICS)))
    flat = delta.reshape(n, -1)
    for start in range(0, repeats, 64):
        part = draws[start:start + 64]
        indices = rng.integers(n, size=(len(part), n))
        counts = np.stack([np.bincount(row, minlength=n) for row in indices])
        part[:] = (counts @ flat).reshape(part.shape) / n
    sampled = rng.integers(len(sizes), size=(repeats, len(sizes)))
    cluster = sums[sampled].sum(1) / sizes[sampled].sum(1)[:, None, None]
    result = {}
    for i, (l, r) in enumerate(pairs):
        result[f"{l}_minus_{r}"] = {
            k: dict(delta_pp=float(delta[:, i, j].mean()),
                    sequence_ci95_pp=np.percentile(draws[:, i, j], [2.5, 97.5]).tolist(),
                    subject_ci95_pp=np.percentile(cluster[:, i, j], [2.5, 97.5]).tolist())
            for j, k in enumerate(METRICS)}
    return dict(bootstrap_seed=seed, repetitions=repeats, method="paired percentile 95%",
                sequence_draw_size=n, subject_draw_size=len(subjects),
                subject_sizes=dict(zip(subjects.tolist(), sizes.tolist())),
                note="Limited subject count. Cluster CI resamples subjects with replacement, "
                     "retaining every clip and weighting by sampled clip count.",
                comparisons=result)


def class_stats(predictions, labels):
    labels = np.asarray(labels)
    correct = hits(predictions, labels)
    rows = []
    for label in np.unique(labels):
        mask = labels == label
        n = int(mask.sum())
        for col, metric in enumerate(METRICS):
            ix = col if col < len(CONDITIONS) else slice(1, None)
            count = {m: int(correct[m][mask, ix].sum()) for m in METHODS}
            denominator = n if isinstance(ix, int) else 3 * n
            net = count["ab"] - count["frozen"]
            rows.append(dict(action=f"A{label+1:03d}", n=n, metric=metric,
                             **{m + "_pct": 100*c/denominator for m, c in count.items()},
                             ab_minus_frozen_pp=100*net/denominator))
    summary = {}
    for metric in METRICS:
        group = [x for x in rows if x["metric"] == metric]
        key = "ab_minus_frozen_pp"
        gain = sorted((x for x in group if x[key] > 0), key=lambda x: -x[key])
        loss = sorted((x for x in group if x[key] < 0), key=lambda x: x[key])
        summary[metric] = dict(improved=len(gain), declined=len(loss),
                               tied=len(group)-len(gain)-len(loss),
                               top3_gain=gain[:3], top3_decline=loss[:3])
    return dict(comparison="ab minus frozen, ties ordered by NTU action ID",
                summary=summary, rows=rows)
