# Minor Degree Assignment

**Synthetic Image Generation of Aerial Blight-Affected Leaves**

**Submitted by:** Shanmukh Datta (24106027) and Mahak (24106047)  
**Submitted to:** Dr. Vikas Chauhan, Department of Information Technology  
**Institute:** NIT Jalandhar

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

## Files

- [Code and notebooks](code/)
- [Evaluation results](results/)
- [Kaggle dataset — synthetic images](https://www.kaggle.com/datasets/shanmukhadattaboda/aerial-gan-genearat)
- [Experiment report](REPORT.md)

The damage-proxy groups are imbalanced and require manual review.
