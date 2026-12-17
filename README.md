# TEMPO-LDM: Temporal Latent Diffusion Model for 3D CT Generation and Prediction

**TEMPO-LDM** is a Latent Diffusion Model (LDM) framework designed for 3D CT image generation and temporal CT prediction. This repository provides a complete, modular pipeline covering 3D autoencoder training, latent-space feature extraction, text-conditioned diffusion backbone pretraining, temporal latent ControlNet training, and end-to-end evaluation.

**Note**: To ensure reproducibility and avoid sharing sensitive medical data, all scripts currently run out-of-the-box using a synthetic `DummyDataset` that generates random 3D volumes. You can easily replace it with your own real 3D CT dataset.

---

## Repository Structure

```text
TEMPO-LDM/
├── models/                           # Core network architectures
├── train_autoencoder_multiwindows.py # Stage 1: Multi-window 3D Autoencoder training
├── extract_latents.py                # Stage 2: Extract latent-space features
├── train_diffusion_main.py           # Stage 3: Text-conditioned diffusion backbone pretraining
├── train_diffusion_controlnet.py     # Stage 4: Temporal ControlNet training
└── test.py                           # Stage 5: Testing and inference script
