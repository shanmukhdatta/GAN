# Experiment report

## Problem and methodology
Aerial blight leaf image generation is investigated as an exploratory data augmentation problem. A StyleGAN2-ADA generator is fine-tuned at 256px from an official LSUN-Dog pretrained checkpoint. Adaptive discriminator augmentation is used to address the limited training dataset. The initial pilot is followed by a generation-only optimization stage, reusing the trained checkpoint without further updates.

The second stage compares four truncation values (0.70, 0.85, 1.00, 1.10) with paired seeds. Training-derived non-green color proxy terciles are used for stratified selection, alongside automated screening and feature diversity. Evaluation uses matched-size Inception feature statistics against the previously used reference set.

## Reported outcome
The experiment discussion reports 560 original images (448 training, 112 reference), training duration 5 h 26 min, 2,000 generated candidates, and 300 selected images. The final reported FID is 162.47, KID 0.137965 and feature diversity 0.168812. The reported proxy-group counts are 196 mild, 100 moderate and 4 severe. These values are provisional transcriptions pending reconciliation with the actual Kaggle output files.

## Interpretation
The numerical selection target was reached as reported, but the intended balance was not. FID and KID measure distribution discrepancy; neither proves clinical or biological validity. No improvement claim is made without the paired baseline results. The reference set was reused and possible dependence between images of the same physical leaf was not resolved. Automated filtering does not establish novelty or replace expert review.

## Conclusion
The work demonstrates an exploratory GAN generation and selection pipeline. Further validation requires actual archived evidence, manual review, independent leaf-level evaluation, and downstream task testing.

## References
- Karras et al., Training Generative Adversarial Networks with Limited Data, NeurIPS 2020: https://arxiv.org/abs/2006.06676
- NVIDIA StyleGAN2-ADA PyTorch: https://github.com/NVlabs/stylegan2-ada-pytorch (research/non-commercial license).
