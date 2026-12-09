# NF-Hierarchical-Prob-UNet

### A Multi-Level Probabilistic Deep Learning Network Augmented With Normalizing Flow for Ambiguous Medical Image Segmentation

[![Paper](https://img.shields.io/badge/IEEE%20Access-Paper-00629B)](https://doi.org/10.1109/ACCESS.2025.3650056)
![Python](https://img.shields.io/badge/Language-Python-3776AB)
![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C)
![Research](https://img.shields.io/badge/Task-Ambiguous%20Segmentation-6B7280)

**Satirtha Paul Shyam · Shaikh Anowarul Fattah · Mohammad Saquib**  
*IEEE Access*, vol. 14, pp. 4063–4079, 2026.  
[Read the paper](https://doi.org/10.1109/ACCESS.2025.3650056) | [IEEE Xplore](https://ieeexplore.ieee.org/document/11321095)

This repository contains the PyTorch implementation of a normalizing flow-augmented hierarchical probabilistic U-Net (NF-HPU-Net) and its conventional hierarchical baseline. Both implementations are provided as standalone Google Colab / Jupyter notebooks.

## 1. Research motivation

Medical image segmentation is inherently ambiguous when different experts provide different valid annotations for the same image. A deterministic U-Net predicts a single mask, whereas a probabilistic segmentation model aims to learn a conditional distribution over plausible masks. Our approach enriches the hierarchical latent representation with normalizing flows to better accommodate complex annotation distributions and generate diverse, spatially coherent segmentation hypotheses.

## 2. Main contributions

- A hierarchical probabilistic architecture with stochastic latent variables at multiple spatial resolutions.
- Feature-conditioned planar normalizing flows applied to the posterior at each of the four latent levels.
- A flow-aware variational objective that accounts for the change of density under invertible transformations.
- Prior sampling for ambiguous segmentation, with distributional evaluation and latent-space exploration.

## 3. Proposed architecture

During training, the posterior receives both the image and an annotation. Its Gaussian base samples are transformed through a sequence of planar flows. The hierarchical prior receives the image and is conditioned on the transformed posterior samples during training. At inference, only the image is required; sampling from the learned prior generates alternative masks.

<p align="center">
  <img src="assets/architecture.png" alt="Published multi-scale flow-augmented hierarchical probabilistic U-Net architecture" width="900">
</p>

*Figure 3 of the paper (p. 4069): the proposed prior–posterior architecture, including flow-based transformations at multiple latent scales and level-wise KL minimization.*

**Training:** a randomly selected annotation and its image condition the posterior; transformed latent samples are injected into both decoder pathways. The reconstruction and flow-aware KL terms jointly guide optimization.

**Inference:** the posterior is not required. Repeated coarse-to-fine sampling from the image-conditioned prior generates multiple segmentation hypotheses.

### Multi-scale latent configuration

| Level (deep to shallow) | Spatial size | Latent channels | Flattened dimension | Planar flows |
| :-- | :--: | :--: | :--: | :--: |
| 1 | 1 × 1 | 6 | 6 | 8 |
| 2 | 2 × 2 | 6 | 24 | 8 |
| 3 | 4 × 4 | 6 | 96 | 8 |
| 4 | 8 × 8 | 6 | 384 | 8 |

The proposed notebook therefore uses 32 planar transformations across the four levels. The baseline uses the same configured latent channel counts without flows.

## 4. Mathematical framework

Let $x$ denote the image, $y$ an annotation, and $z_\ell$ the latent variable at level $\ell$. The hierarchy models the conditional dependencies between the levels. With levels ordered from coarse to fine, the prior can be written as

$$
p_\theta(z\mid x)=\prod_{\ell=1}^{L}p_\theta(z_\ell\mid x,z_{<\ell}).
$$

### 4.1. Gaussian base posterior

For each level, the posterior predicts the mean and standard deviation of a diagonal Gaussian, conditioned on the image, annotation and preceding latent variables. A differentiable base sample is generated using reparameterization:

$$
z_{\ell,0}=\mu_\ell+\sigma_\ell\odot\epsilon,\qquad \epsilon\sim\mathcal N(0,I).
$$

### 4.2. Planar normalizing flows

Each planar transformation takes the form

$$
z_{\ell,k}=z_{\ell,k-1}+\hat u_{\ell,k}\tanh(w_{\ell,k}^{\mathsf T}z_{\ell,k-1}+b_{\ell,k}).
$$

The flow parameters are predicted from decoder features. The implementation uses a reparameterized $\hat u$ to satisfy the planar-flow invertibility condition (for nonzero $w$). For $K$ successive transformations, the change-of-variables formula gives

$$
\log q_{\ell,K}(z_{\ell,K})=\log q_{\ell,0}(z_{\ell,0})-\sum_{k=1}^{K}\log\left|\det J_{\ell,k}\right|.
$$

Here $J_{\ell,k}$ is the Jacobian of the $k$-th transformation. For a planar flow, the determinant can be evaluated using the rank-one update:

$$
\det J=1+\hat u^{\mathsf T}w\left[1-\tanh^2(w^{\mathsf T}z+b)\right].
$$

Conditioning on the image, annotation and earlier latent levels is omitted from the density notation for readability.

### 4.3. Training objective

The flow-aware KL term at each level is estimated using the transformed posterior sample and its base density:

$$
\widehat{D}_{\mathrm{KL},\ell}=\log q_{\ell,0}(z_{\ell,0})-\log p_\ell(z_{\ell,K})-\sum_{k=1}^{K}\log|\det J_{\ell,k}|.
$$

The notebook minimizes a negative evidence lower bound (ELBO) objective with pixel-wise cross-entropy reconstruction and hierarchical KL regularization:

$$
\mathcal L=\mathcal L_{\mathrm{CE}}+\beta\sum_{\ell=1}^{L}\widehat{D}_{\mathrm{KL},\ell}.
$$

The baseline retains its original analytic diagonal-Gaussian KL and reduction convention; consult the model code for exact reductions.

## 5. Published results

Generalized energy distance (GED) measures the discrepancy between the distribution of generated masks and the distribution of reference annotations. Using $d(A,B)=1-\mathrm{IoU}(A,B)$, the squared GED is

$$
D_{\mathrm{GED}}^2=2\mathbb E[d(S,Y)]-\mathbb E[d(S,S')]-\mathbb E[d(Y,Y')].
$$

Lower values indicate better distributional agreement. The results below are taken directly from the published article (Tables 1–2, p. 4072).

### LIDC-IDRI: GED across sample counts (Table 1)

| Model | 1 sample | 2 samples | 4 samples | 8 samples | 16 samples |
| :-- | --: | --: | --: | --: | --: |
| Probabilistic U-Net | 0.5781 | 0.3845 | 0.2841 | 0.2331 | 0.2100 |
| Hierarchical Probabilistic U-Net | 0.6042 | 0.3784 | 0.2692 | 0.2174 | 0.1880 |
| NF Probabilistic U-Net | 0.5389 | 0.3378 | 0.2390 | 0.1956 | 0.1712 |
| **Proposed NF-HPU-Net** | **0.4815** | **0.2912** | **0.2002** | **0.1547** | **0.1285** |

At 16 samples, the proposed model reduces GED by **31.6%** relative to the hierarchical baseline and by **24.9%** relative to NF Probabilistic U-Net (computed from the rounded published scores).

<p align="center">
  <img src="assets/ged_scores.png" alt="Published GED scatter plot at one, two, four, eight and sixteen samples" width="620">
</p>

*Figure 4 (p. 4072): GED decreases as more segmentation hypotheses are sampled; black markers indicate the mean.*

### Comparison with other ambiguity-aware methods (Table 2)

| LIDC-IDRI method | GED ↓ | ISBI method | GED ↓ |
| :-- | --: | :-- | --: |
| PixelSeg | 0.243 | ProbU-Net | 0.329 |
| CIMD | 0.234 | PhiSeg | 0.289 |
| MoSE | 0.234 | cFlowNet | 0.306 |
| SegGPT | 0.392 | SegGPT | 0.527 |
| SEEM | 0.381 | SEEM | 0.522 |
| SAM | 0.361 | SAM | 0.491 |
| A-SAM | 0.228 | A-SAM | 0.276 |
| AmbiSSL | 0.1620 | AmbiSSL | 0.2444 |
| **Proposed** | **0.154** | **Proposed** | **0.201** |

The article reports the Table 2 comparison separately from the sample-count study in Table 1. Its LIDC-IDRI value of 0.154 is retained as printed rather than substituted for the 16-sample value of 0.1285. These are published results, not newly reproduced measurements from the notebooks.

### Qualitative segmentation: LIDC-IDRI

<p align="center">
  <img src="assets/segmentation_results.png" alt="CT images, four expert masks, posterior reconstructions and diverse prior samples" width="900">
</p>

*Figure 5 (p. 4073): two CT examples with different degrees of inter-rater agreement. Posterior reconstructions follow the selected annotation, while prior samples capture alternative masks, including an empty prediction in the more ambiguous case.*

### Boundary variability and empty-mask ambiguity

<p align="center">
  <img src="assets/boundary_variability.png" alt="Prior segmentation samples, zoomed masks and red boundary contours" width="900">
</p>

*Figure 6 (p. 4074): an example with two empty reference masks and two non-empty reference masks. Three of the eight prior samples are empty; non-empty samples show variations in lesion contours.*

### Qualitative segmentation: BraTS 2017

<p align="center">
  <img src="assets/brats_results.png" alt="Two BraTS MRI cases with four reference tumor-mask variants and eight prior samples each" width="900">
</p>

*Figure 7 (p. 4074): generated masks cover different tumor-region definitions in two MRI cases. The reference variants are constructed from tumor subregions, rather than four independently collected expert annotations.*

### Latent grid analysis

<p align="center">
  <img src="assets/latent_grid.png" alt="Two LIDC-IDRI latent traversal grids with concentric standard-deviation contours" width="900">
</p>

*Figure 8 (p. 4075): traversal of two latent dimensions while fixing the others illustrates coverage of alternative segmentation modes in the high-density region.*

### Proposed model vs. hierarchical baseline

<p align="center">
  <img src="assets/latent_comparison.png" alt="Side-by-side latent grids and selected mask samples for the proposed and baseline hierarchical models" width="900">
</p>

*Figure 9 (p. 4076): the proposed model (a) is compared with the conventional HPU-Net (b); the selected examples illustrate improved mask coherence and reduced artifacts.*

> **Figure attribution:** Figures 3–9 are reproduced from S. P. Shyam, S. A. Fattah and M. Saquib, [A Multi-Level Probabilistic Deep Learning Network Augmented With Normalizing Flow for Ambiguous Medical Image Segmentation](https://doi.org/10.1109/ACCESS.2025.3650056), IEEE Access, vol. 14, pp. 4063–4079, 2026. © 2025 The Authors, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figures were cropped from the published PDF and rendered as PNGs; their visual content has not been redesigned. The captions here are concise descriptions of the original figures.

**Dataset scope:** the paper reports results on LIDC-IDRI, ISBI and BraTS; the two released notebooks currently target LIDC-IDRI only.

## 6. Repository structure

```text
NF-Hierarchical-Prob-UNet/
├── README.md
├── 01_NF_Hierarchical_Prob_UNet.ipynb
├── 02_Baseline_Hierarchical_Prob_UNet.ipynb
└── assets/
    ├── architecture.png
    ├── ged_scores.png
    ├── segmentation_results.png
    ├── boundary_variability.png
    ├── brats_results.png
    ├── latent_grid.png
    └── latent_comparison.png
```

| Notebook | Description | Run |
| :-- | :-- | :-- |
| [01_NF_Hierarchical_Prob_UNet.ipynb](01_NF_Hierarchical_Prob_UNet.ipynb) | Proposed flow-augmented model | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shyam-afk/NF-Hierarchical-Prob-UNet/blob/main/01_NF_Hierarchical_Prob_UNet.ipynb) |
| [02_Baseline_Hierarchical_Prob_UNet.ipynb](02_Baseline_Hierarchical_Prob_UNet.ipynb) | Conventional hierarchical baseline | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shyam-afk/NF-Hierarchical-Prob-UNet/blob/main/02_Baseline_Hierarchical_Prob_UNet.ipynb) |

## 7. Getting started

Open a notebook in Google Colab and select a GPU runtime. For local execution, install Jupyter and the required packages in a suitable Python environment. Choose the PyTorch build appropriate for your hardware.

```bash
pip install torch numpy pandas matplotlib tensorboard jupyter
```

### Dataset

The notebooks expect preprocessed [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) pickle files, not raw DICOM data. Each dictionary record contains:

- `image`: a 2D CT image or crop;
- `masks`: four binary annotations for that image;
- `series_uid`: the associated series identifier.

Use trusted pickle files only. Neither the preprocessed dataset nor the trained model weights are included. Raw-data preprocessing is not provided in this release; follow the paper and your authorized dataset preparation pipeline.

Set `DATA_DIR` and `DATA_FILE` in the configuration cell. When using Google Drive, uncomment the mount commands. Set `SPLIT_PATH` to the same persistent location in both notebooks to reuse the same split across Colab sessions.

### Training configuration

| Setting | Notebook default |
| :-- | :-- |
| Image size | 128 × 128 |
| Latent channels | (6, 6, 6, 6) |
| Batch size | 12 |
| Epochs | 35 |
| Optimizer | Adam |
| Learning rate | 1e-4 |
| Weight decay | 1e-5 |
| ELBO beta | 1.0 |
| Random seed | 42 |
| Train / validation split | 80% / 20% (sample-level default) |

These are the released notebook defaults, not a claim that every published experiment used them. For a new medical-imaging benchmark, use a patient-disjoint split with validated patient identifiers to avoid leakage. The default split is not guaranteed patient-disjoint.

### Training and evaluation

All run flags default to `False`. Enable the desired operation in the configuration cell before running the notebook from top to bottom:

| Flag | Operation |
| :-- | :-- |
| `RUN_TRAINING` | Train the model and save checkpoints |
| `RUN_EVALUATION` | Load weights and compute GED and sample diversity at 1, 2, 4, 8 and 16 samples |
| `RUN_VISUALIZATION` | Show reference annotations and sampled predictions |
| `RUN_LATENT_TRAVERSAL` | Explore the prior latent space |

For evaluation, point `CHECKPOINT_PATH` to a compatible model state dictionary. The proposed and baseline checkpoints are saved to separate directories (`runs/nf_hpu_net` and `runs/baseline`).

## 8. Reproducibility notes

- The notebooks are reorganized versions of the original research notebook. Baseline training and evaluation routines were adapted for independent execution, rather than reconstructed from a verified baseline training log.
- The original dataset split, checkpoints and complete training logs are not bundled. The new seeded split should not be confused with the original publication split.
- The original GED implementation assigns distance 1 to two empty masks, includes diagonal pairs, and averages batch-level GED values. Set `EMPTY_EMPTY_DISTANCE_ZERO=True` to use zero distance for two empty masks; report the chosen convention and use it consistently across models.
- Alternative-flow ablations and the original posterior traversal experiments are not included in these two notebooks. Consult the article for these research analyses.
- Full training, checkpoint compatibility and reproduction of published scores have not been independently verified for this release.

## 9. Citation

If you use this work in your research, please cite:

```bibtex
@article{shyam2026multilevel,
  author  = {Shyam, Satirtha Paul and Fattah, Shaikh Anowarul and Saquib, Mohammad},
  title   = {A Multi-Level Probabilistic Deep Learning Network Augmented With Normalizing Flow for Ambiguous Medical Image Segmentation},
  journal = {IEEE Access},
  year    = {2026},
  volume  = {14},
  pages   = {4063--4079},
  doi     = {10.1109/ACCESS.2025.3650056}
}
```

## 10. Usage and contact

This implementation is intended for research, not clinical deployment. Code reuse is subject to the repository's license or the authors' permission; publication access does not itself grant a code license. Please refer to the paper for author affiliations and correspondence, or use GitHub Issues for implementation-related questions.
