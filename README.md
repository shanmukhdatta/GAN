# Minor Degree Assignment — Artificial Intelligence

**Synthetic Image Generation of Aerial Blight-Affected Leaves**

**Submitted by:** Shanmukh Datta (24106027) and Mahak (24106047)  
**Submitted to:** Dr. Vikas Chauhan  
**Department:** Information Technology  
**Minor degree:** Artificial Intelligence  
**Institute:** NIT Jalandhar

**[Kaggle Dataset — Download Synthetic Images](https://www.kaggle.com/datasets/shanmukhadattaboda/aerial-gan-genearat)**

## Objective

Generate synthetic aerial blight leaf images using StyleGAN2-ADA trained on a limited dataset.

## Method

Data preprocessing → GAN training → image generation → quality screening → evaluation.

The dataset contains 560 real images (448 training and 112 reference). Images are resized to 256 × 256.

Images were selected by removing near-blank and duplicate samples, then choosing diverse candidates across color-based damage-proxy groups.

## Final results

| Metric | Value |
|---|---:|
| Generated candidates | 2,000 |
| Selected images | 300 |
| FID | 162.47 |
| KID | 0.137965 |
| Feature diversity | 0.168812 |

Reported values; synthetic images are shared separately on Kaggle.

## Image selection

We generated 2,000 candidate images using the trained StyleGAN2-ADA model and selected 300 images after automated quality screening.

Near-blank images, images with unsuitable foreground coverage, exact copies and near-duplicate samples were filtered out.

Inception-v3 features and greedy farthest-point sampling were used to select diverse images based on cosine distance.

The selected images are grouped into three types: **mild proxy, moderate proxy and severe proxy**, based on the non-green foreground fraction. These groups are color-based proxies, not expert-validated disease severity labels.

## Files

- [Code and notebooks](code/)
- [Evaluation results](results/)
- [Experiment report](REPORT.md)

The damage-proxy groups are imbalanced and require manual review.
