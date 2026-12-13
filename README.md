# Aerial Blight Synthetic Image Generation
Minor degree project | Shanmukh Datta | NIT Jalandhar

## Objective
Generate synthetic aerial blight leaf images using StyleGAN2-ADA transfer learning with a limited real dataset, then investigate truncation and diversity-aware selection without retraining.

## Repository
- [Code](code/README.md): modular Python training and optimization stages, execution runner, and original notebooks.
- [Results](results/): reported metrics and reconstructed graphs.
- [Report](REPORT.md): methodology, outcomes and limitations.

## Method
560 real images → 448 training / 112 reference → 256px StyleGAN2-ADA fine-tuning (LSUN-Dog pretrained checkpoint) → pilot screening → paired truncation ablation (0.70, 0.85, 1.00, 1.10) → proxy-stratified diversity-aware selection → matched-size FID/KID evaluation.

## Reported outcomes
| Measure | Pilot | Optimized |
|---|---:|---:|
| Candidates | 600 | 2,000 |
| Selected | 105 | 300 |
| FID | 169.13 | 162.47 |
| KID | 0.157881 | 0.137965 |
| Feature diversity | 0.121462 | 0.168812 |

Training duration reported: 5 h 26 min. Values are transcribed from prior experiment discussion, not independently reconciled with the raw archives.

![Reported proxy distribution](results/graphs/proxy_distribution.svg)

## Reproduce
Run the training notebook with Kaggle GPU and Internet enabled and the authorized dataset attached privately. Attach its successful Leaf_GAN_Results.zip to the optimization notebook. Run the latter to produce Aerial_Blight_Optimized_Submission.zip. Only use trusted checkpoints.

## Evidence and limitations
Original generated images, executed output archives, original graphs and raw evaluation tables were not available in the connected files. Reconstructed charts are labeled as such. Notebook source copies have cleared outputs. The generator is unconditional; severity is a color proxy, not expert annotation. The groups are imbalanced (196/100/4), reference data were reused, leaf-level independence is unverified, and manual review is pending. No downstream classification benefit or biological progression is demonstrated. NVIDIA research/non-commercial license applies.
