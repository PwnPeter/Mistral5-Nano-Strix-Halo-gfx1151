# Paired receipt statistical comparison

Use Python 3.11 or later. `paired.py` and `receipts.py` use only the standard library.

## Compare paired receipts

```sh
python3 paired.py left.json right.json
```

| JSON input | Rule |
| --- | --- |
| Receipt | Use exactly the six named fields. The reader rejects duplicate keys and extra top-level fields, including `synthetic`. |
| Types | Use nonblank strings unless specified. Use 64 lowercase hexadecimal characters per SHA-256 digest. |
| Lists | Supply at least one row per list. Match row keys exactly once across files, in any order. |
| `label` | Different in each file. |
| `family` | Same in both files. |
| `reference_sha256` | Same digest of the prefix set, oracle, estimator and width. |
| `quality` | Key: `id`. Match `cluster` across files. Group dependent prefixes together. Give the KLD in `nats` (finite number ≥ 0) and `top1` (boolean agreement with the reference). |
| `tasks` | Key: `id` (input and grading protocol). Match `kind` across files. Give `passed` as a boolean. |
| `speed` | Key: `metric` and `block` (integer ≥ 0). Match `prompt_sha256` (all input texts in request order) and `tokens` (positive integer output budget). Give `rate` in tokens per second (finite number > 0). |

| Output | Interpretation |
| --- | --- |
| `delta` | Left minus right. Negative KLD differences and positive accuracy differences favor the left engine. |
| `paired_ratio` | Exponential of the median log ratio (left speed divided by right). Values above 1 favor the left engine. Minimum and maximum are observed ratios. |
| `ci95` | Null below eight independent clusters or tasks, for KLD intervals at most four rounding units wide at the larger mean, or if all tasks agree. See `ci95_reason`. |
| KLD | Row-weighted mean. For 8 to 63 clusters, use a cluster-adjusted t interval with one fewer degree of freedom than clusters. For 64 or more, use 5,000 whole-cluster bootstrap draws (seed 1729). |
| Task accuracy | Clopper-Pearson bounds on both one-sided win rates, with a Bonferroni correction for four tails. The exact two-sided McNemar test gives `mcnemar_p`. |
| `same_direction` | Whether both differences favor the same engine. Null if either interval includes zero or is unavailable, either difference is zero, or `mcnemar_p` exceeds 0.05. |
