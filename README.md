# Spatio-Temporal Traffic Forecasting
### Deterministic, Recurrent, and Diffusion-Based Deep Learning for Urban Traffic Volume & Speed Prediction

**Author:** Ananda Jana
**Institution:** IISER Thiruvananthapuram


---

## Overview

This project investigates three deep learning paradigms — **convolutional (U-Net)**, **recurrent (ConvLSTM)**, and **generative (conditional residual diffusion)** — for predicting short-horizon urban traffic volume and speed from historical traffic maps. Rather than treating these as competing one-off models, the project is designed as a controlled comparison: the same dataset, input windows, and road-masked evaluation protocol are used across all three, so that differences in performance can be attributed to architecture rather than setup.

The diffusion component is the project's central contribution: instead of generating a full traffic forecast from scratch, it is trained as a **residual refiner** on top of a frozen U-Net, learning to correct the baseline's errors through iterative denoising (DDIM) — with the added ability to sample multiple plausible corrections per input, probing whether generative diversity can double as forecast uncertainty.

## Problem Statement

> Given traffic volume, speed, and directional information from the past 60 minutes (12 historical frames), predict traffic volume and speed maps for the next 30 minutes (6 future frames each), while capturing the spatial sparsity and temporal dynamics of urban road networks.

## Dataset

- **Source:** Traffic4Cast 2021 (Berlin, with preliminary zero-shot transfer to Istanbul)
- **Format:** HDF5, one file per day — 288 frames/day at 5-minute resolution, 495×436 spatial grid (~100m resolution)
- **Features:** Volume, speed, heading direction (one-hot encoded)
- **Split:** 50 training / 7 validation / 14 test days (weekday-balanced, seeded sampling)
- **Preprocessing:** Normalization, road-mask generation from ground-truth volume, day-isolated windowing (no window crosses a day boundary)

## Models

| Model | Role | Key Idea |
|---|---|---|
| **U-Net** | Deterministic baseline | Encoder–decoder CNN with skip connections; treats 12 input frames as stacked channels |
| **ConvLSTM** | Recurrent comparison | Processes frames sequentially, carrying a hidden state forward in time, to test whether explicit temporal memory improves on U-Net's implicit handling |
| **Conditional Residual Diffusion** | Generative refiner | Learns the distribution of U-Net's *residual errors* (not the forecast itself), conditioned on the U-Net output and recent frames; trained with a road-weighted v-prediction loss and sampled via 20-step DDIM for multiple candidate corrections |

All three are evaluated with **road-masked MAE/RMSE/R²** (error only where traffic exists) alongside **whole-map MAE** (which also penalizes hallucinated traffic in empty regions) — a loss/metric design built specifically to handle the extreme sparsity of traffic maps (~91–94% zero-valued pixels).

# UNet
<img width="1200" height="800" alt="U-Net Architecture" src="https://github.com/user-attachments/assets/a2452898-0372-484c-9024-df0bef94aadd" />

# ConvLSTM
<img width="1355" height="904" alt="ConvLSTM Model Architecture" src="https://github.com/user-attachments/assets/bd656252-36fb-4a79-8945-b08fe7c62949" />

# Conditional Residual Diffusion
<img width="1323" height="883" alt="Residual Diffusion Pipeline" src="https://github.com/user-attachments/assets/3cf14422-2f67-4cbf-a46d-2a4324cbdac5" />



## Key Findings

- The **U-Net baseline** remained the strongest or most competitive model on both volume and speed across validation and test splits.
- **ConvLSTM** matched or slightly exceeded U-Net on volume, but underperformed on speed — suggesting temporal recurrence alone doesn't uniformly help.
- **Diffusion refinement consistently underperformed** the frozen U-Net it was correcting. Diagnosis: the U-Net's residual error carried too little learnable structure (especially for speed, where the baseline was already accurate), so the diffusion model's sampling noise outweighed any genuine correction — compounded by a training budget too short for the denoising loss to converge.
- Each model's limitation was distinct: U-Net lacked a mechanism for expressing forecast uncertainty; diffusion lacked a strong enough residual signal (and training budget) to correct; ConvLSTM was not yet evaluated on richer metrics or at full validation scale.
  <img width="1439" height="1187" alt="image" src="https://github.com/user-attachments/assets/10a6fb32-cb4c-4e07-a2ac-56366cb2482f" />


## Future Work

Training diffusion end-to-end (rather than as a residual correction), sparsity-aware output modeling for volume, cross-city domain adaptation (Istanbul), richer conditioning (time/weather/events), and calibration of diffusion's sample spread as a genuine uncertainty estimate.

## Tech Stack & Skills

**Languages & Frameworks:** Python · TensorFlow / Keras · NumPy · Pandas · Matplotlib
**Deep Learning Architectures:** Convolutional Neural Networks (U-Net, encoder–decoder with skip connections) · Recurrent Neural Networks (ConvLSTM) · Generative Diffusion Models (DDIM sampling, v-prediction, cosine noise scheduling)
**Core ML Techniques:** Spatiotemporal forecasting · Conditional generative modeling · Residual learning · Custom loss design (road-weighted / masked MAE) · Mixed-precision training · EMA weight averaging · Zero-shot cross-domain transfer evaluation
**Data Engineering:** Large-scale HDF5 time-series pipelines · Windowed sequence generation · Normalization & feature encoding · Reproducible train/val/test splitting
**Tooling & Practices:** Google Colab / Drive-based resumable training pipelines · Experiment checkpointing & recovery · Quantitative model evaluation & benchmarking · Technical reporting and presentation


## References

1. Staudemeyer, R. C., & Morris, E. R. (2019). *Understanding LSTM — A tutorial into Long Short-Term Memory Recurrent Neural Networks.* [arXiv:1909.09586](https://arxiv.org/abs/1909.09586)
2. IARAI. (2021). *Traffic4Cast 2021: Temporal and Spatial Few-Shot Transfer Learning in Traffic Map Movie Forecasting.* [Dataset](https://github.com/iarai/NeurIPS2021-traffic4cast)
3. Zhang, Y., et al. (2023). *A Unified Conditional Framework for Diffusion-Based Image Restoration.* NeurIPS 36. [arXiv:2305.20049](https://arxiv.org/abs/2305.20049)
4. Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
5. Li, Y., Yu, R., Shahabi, C., & Liu, Y. (2018). *DCRNN: Diffusion Convolutional Recurrent Neural Network for Data-Driven Traffic Forecasting.* ICLR 2018. [OpenReview](https://openreview.net/forum?id=SJiHXGWAZ)
