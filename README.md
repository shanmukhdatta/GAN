# Minor Degree Assignment

## Synthetic Image Generation of Aerial Blight-Affected Leaves Using StyleGAN2-ADA

**Submitted by:** Shanmukh Datta  
**Institution:** National Institute of Technology, Jalandhar  
**Submission type:** Minor Degree Assignment  

## 1. Abstract

Obtaining sufficient disease-affected leaf images for agricultural image analysis can be difficult. This assignment investigates the use of a generative adversarial network to produce synthetic aerial blight leaf images from a limited real-image dataset. StyleGAN2-ADA transfer learning is combined with automated image-quality screening, truncation-based sampling and diversity-aware selection. The reported final output consists of 300 selected synthetic images from a pool of 2,000 candidates. Distribution similarity and diversity are evaluated using Inception-v3 features, Fréchet Inception Distance (FID), Kernel Inception Distance (KID) and mean pairwise cosine distance.

## 2. Problem statement and objectives

- Develop a synthetic image generation workflow for aerial blight-affected leaves using limited training data.
- Fine-tune StyleGAN2-ADA at 256 × 256 resolution using adaptive discriminator augmentation.
- Select diverse, automatically screened synthetic images while attempting to cover different color-based damage-proxy groups.
- Evaluate the final images against real reference images and document reproducibility and limitations.

## 3. Dataset

| Parameter | Reported value |
|---|---:|
| Original images | 560 |
| GAN training images | 448 |
| Real reference images | 112 |
| Training/reference split | 80% / 20% |
| Image resolution | 256 × 256 |
| Training duration | 5 h 26 min |

Images are converted to RGB, resized with aspect-ratio-preserving letterboxing and screened for exact duplicates. The reference images are excluded from GAN training. Independence at physical-leaf level has not been established.

## 4. Methodology

```mermaid
flowchart TD
    A["Real leaf images"] --> B["Preprocessing and train/reference split"]
    B --> C["StyleGAN2-ADA transfer learning"]
    C --> D["Latent sampling and truncation selection"]
    D --> E["Quality screening and diversity-aware selection"]
    E --> F["Final synthetic image dataset"]
    F --> G["Feature extraction and evaluation"]
    B --> H["Real reference images"]
    H --> G
```

1. **Preprocessing:** Prepare images at 256 × 256 resolution and separate training and reference sets.
2. **GAN training:** Fine-tune StyleGAN2-ADA from the official LSUN-Dog pretrained checkpoint with adaptive discriminator augmentation.
3. **Sampling:** Evaluate truncation settings 0.70, 0.85, 1.00 and 1.10 with paired latent seeds. Reuse the trained checkpoint without further training.
4. **Selection:** Reject near-blank images, invalid foreground proportions, exact training copies and near-identical thumbnails; apply greedy diversity-aware selection with training-derived damage-proxy groups.
5. **Evaluation:** Extract 2,048-dimensional Inception features; calculate matched-sample FID and KID, feature diversity and nearest-neighbor similarity.

## 5. Final evaluation results

Only the final selected dataset is presented here.

| Evaluation measure | Final reported result | Interpretation |
|---|---:|---|
| Candidate pool | 2,000 | Images available for final selection |
| Selected synthetic images | 300 | Final automatically screened candidates |
| Selection fraction | 15% | 300 / 2,000 |
| FID ↓ | 162.47 | Real–synthetic feature distribution discrepancy |
| KID ↓ | 0.137965 | Unscaled kernel-based feature distribution discrepancy |
| Feature diversity ↑ | 0.168812 | Mean pairwise cosine distance among synthetic features |

FID and KID are lower-is-better metrics; feature diversity measures variation, not realism. These values are reported experiment results, pending verification against the original output archive. No universal quality threshold is assumed.

### Relative damage-proxy coverage

| Color-based proxy group | Selected images | Share |
|---|---:|---:|
| Mild proxy | 196 | 65.33% |
| Moderate proxy | 100 | 33.33% |
| Severe proxy | 4 | 1.33% |
| Total | 300 | 100% |

![Reported final damage-proxy distribution](results/graphs/proxy_distribution.svg)

The figure is reconstructed from the reported counts. These are relative non-green foreground groups rather than expert-annotated disease-severity classes. The intended balanced quota was not achieved.

See the [detailed evaluation methodology and evidence inventory](results/README.md) for definitions, calculation procedures and expected output files.

## 6. Implementation and repository organization

| Resource | Description |
|---|---|
| [code/training/](code/training/) | Data preparation, model setup, training, generation and evaluation |
| [code/optimization/](code/optimization/) | Truncation ablation, screening, diversity-aware selection and evaluation |
| [code/run_pipeline.py](code/run_pipeline.py) | Ordered execution of modular stages |
| [Training notebook](code/Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb) | Original training workflow |
| [Sampling and evaluation notebook](code/Aerial_Blight_GAN_Optimization_Final.ipynb) | Final generation and evaluation workflow |
| [results/](results/) | Reported metrics, figure and evidence documentation |
| [REPORT.md](REPORT.md) | Detailed experiment report |

## 7. Reproducibility and result archive

Use a Kaggle-compatible GPU environment with the authorized dataset and required dependencies. Configure input paths in the notebooks or modular configuration files. Run the training workflow before the generation and selection workflow.

```bash
python code/run_pipeline.py training
python code/run_pipeline.py optimization
```

The second workflow requires the successful training archive (`Leaf_GAN_Results.zip`) or its unpacked contents. The final output is `Aerial_Blight_Optimized_Submission.zip`, which is designed to contain the selected images, evaluation CSVs, graphs, generation manifest and checkpoint.

The final archive may be shared separately as a private Kaggle Dataset with authorized reviewers. Its dataset URL has not yet been supplied. The notebook source files in this repository do not contain executed output cells, and the original images and raw evaluation graphs have not yet been attached to GitHub. The modular runner has not been independently GPU-tested.

## 8. Conclusion and limitations

The assignment implements a GAN-based synthetic leaf generation and selection workflow and reports a final set of 300 candidate images. The group imbalance, small-sample FID, reused reference set and lack of verified leaf-level independence limit interpretation. The unconditional generator does not produce validated severity labels or biological progression. Manual visual review and downstream classifier evaluation are required before the images can be treated as validated augmentation data.

## 9. References

- Karras et al. (2020), [Training Generative Adversarial Networks with Limited Data](https://arxiv.org/abs/2006.06676).
- [NVIDIA StyleGAN2-ADA PyTorch implementation](https://github.com/NVlabs/stylegan2-ada-pytorch), subject to its research/non-commercial license.
- Heusel et al. (2017), [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium](https://arxiv.org/abs/1706.08500).
- Bińkowski et al. (2018), [Demystifying MMD GANs](https://arxiv.org/abs/1801.01401).

