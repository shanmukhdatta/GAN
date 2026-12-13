# Results

300 synthetic images were selected from 2,000 candidates.

| Metric | Reported value | Meaning |
|---|---:|---|
| FID | 162.47 | Real–synthetic feature distribution distance |
| KID | 0.137965 | Kernel-based distribution discrepancy |
| Feature diversity | 0.168812 | Mean pairwise cosine distance |

Lower FID and KID indicate closer distributions. Diversity measures variation, not image quality. Evaluation uses Inception-v3 features.

## Image distribution

![Reported damage-proxy distribution](graphs/proxy_distribution.svg)

Mild: 196, moderate: 100, severe: 4. These are color-based proxy groups, not validated disease severity labels. The graph is reconstructed from reported counts.

[Metrics CSV](reported_metrics.csv) · [Evaluation code](../code/optimization/07_evaluation.py)

[Download the synthetic image dataset on Kaggle](https://www.kaggle.com/datasets/shanmukhadattaboda/aerial-gan-genearat).

Original evaluation graphs and raw metrics are not attached here; manual review is pending.
