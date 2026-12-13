# Aerial Blight Synthetic Image Generation — Minor Degree Project

**Shanmukh Datta | NIT Jalandhar**

## Objective
Investigate whether transfer learning with StyleGAN2-ADA can generate diverse synthetic images of aerial blight affected leaves from a limited dataset.

## Workflow
560 real images → 448 training / 112 reference → 256px StyleGAN2-ADA transfer learning → automated quality screening → truncation ablation → diversity-aware selection → matched-sample FID/KID evaluation.

## Notebooks
1. [Training and initial pilot](notebooks/Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb)
2. [Generation-only optimization](notebooks/Aerial_Blight_GAN_Optimization_Final.ipynb)

## Reported results
See [results table](results/reported_metrics.csv) and [experiment report](REPORT.md). Results are transcribed from the earlier experiment discussion, not independently verified against raw archives in this repository.

## Reproduction
Use Kaggle GPU with Internet enabled. Attach the authorized original dataset privately, run notebook 1, and attach the successful Leaf_GAN_Results.zip to notebook 2. Run notebook 2 to produce Aerial_Blight_Optimized_Submission.zip. The notebook contains dependency installation and configuration. Use trusted checkpoint files only.

## Limitations
The GAN is unconditional; non-green color fractions are damage proxies rather than validated severity labels. The target of balanced groups was not achieved. Expert manual review is pending, leaf-level independence is unverified, and the prior reference set was reused. No biological progression or downstream classification benefit is demonstrated. NVIDIA research/non-commercial license applies.

[Evidence status](results/README.md)
