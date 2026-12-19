<h1 align="center">Koopman-Guided Diffusion for<br>Probabilistic Time Series Forecasting</h1>

<p align="center">
  <b>CIKM 2026</b><br>
  Haokai Wang<sup>*</sup>, Chang Fang<sup>*</sup>, Wangqiu Zhou, Yufan Wang, Qi Song<sup>†</sup><br>
  <sub>University of Science and Technology of China · Hefei University of Technology</sub><br>
  <sub><sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding author</sub>
</p>

<p align="center">
  <a href="https://doi.org/10.1145/3799682.3841028"><img src="https://img.shields.io/badge/Paper-CIKM%202026-2563eb?style=flat-square" alt="CIKM 2026 paper"></a>
  <a href="https://arxiv.org/abs/2612.28221"><img src="https://img.shields.io/badge/arXiv-2612.28221-b31b1b?style=flat-square" alt="arXiv 2612.28221"></a>
  <a href="https://github.com/khwhk/KoopDiff"><img src="https://img.shields.io/badge/Code-KoopDiff-0f766e?style=flat-square&amp;logo=github" alt="KoopDiff code"></a>
</p>

## 📖 Overview

This repository provides the implementation of **KoopDiff: Koopman-Guided Diffusion for Probabilistic Time Series Forecasting**.

KoopDiff performs diffusion in a learned Koopman subspace, where temporal dynamics are approximately linear. We first construct this subspace through Dynamical Subspace Alignment (DSA), then use analytical Koopman predictions as a Dynamical Prior to guide diffusion. Experiments on eight datasets demonstrate its effectiveness in both probabilistic and point forecasting.

<p align="center">
  <img src="assets/framework.png" alt="The two-stage KoopDiff framework" width="100%">
  <br><sub>The overall framework of KoopDiff.</sub>
</p>

<p align="center">
  <img src="assets/main-results.png" alt="Main probabilistic and point forecasting results on eight datasets" width="100%">
  <br><sub>Main results on eight datasets (Tables 2 and 3 of the paper).</sub>
</p>

## 🚀 Quickstart

### 📦 Installation

We recommend Python 3.10. Install the necessary dependencies by running:

```bash
pip install -r requirements.txt
```

### 📂 Dataset

Unzip the dataset:

```bash
unzip dataset.zip
```

### ▶️ Running the Training and Inference

For hyperparameter tuning, append `--skip_test` to the training commands. Pre-training and point forecasting use validation loss for early stopping. Diffusion uses validation CRPS estimated from up to two batches per epoch. Once the settings are fixed, run the diffusion or point forecasting script with `--is_training 0` to evaluate the saved checkpoint.

You can train and test the model using the provided shell scripts. The training process consists of two phases. For KoopDiff on the ETTh1 dataset, execute the following commands:

**Step 1: Pre-training**

```bash
bash ./scripts/long_term_forecast/ETT_script/KoopDiff_ETTh1_pretrain.sh
```

*Note:* After pre-training finishes, it will generate a specific setting name (e.g., `long_term_forecast_ETTh1_168_192_Phase1_KoopDiff...`).

**Step 2: Diffusion Training and Testing**

Run the diffusion script after pre-training. It uses the checkpoint from Step 1 with the default settings.

```bash
bash ./scripts/long_term_forecast/ETT_script/KoopDiff_ETTh1.sh
```

*Note:* KoopDiff's diffusion evaluation requires CUDA. The scripts use GPU 0 by default. Set `CUDA_VISIBLE_DEVICES` to select another GPU, or pass `--koopdiff_setting` if you changed the pre-training setting. Scripts for the other datasets are provided in [`scripts/long_term_forecast/`](scripts/long_term_forecast/).

### 📊 Point Forecasting Baselines

Each dataset has scripts for DLinear, NLinear, iTransformer, PatchTST, and TSMixer alongside the KoopDiff scripts. They use a look-back window of 168 and a forecast horizon of 192, and report MSE and MAE.

```bash
bash scripts/long_term_forecast/ETT_script/PatchTST_ETTh1.sh
bash scripts/long_term_forecast/Weather_script/TSMixer.sh
```

## 🏆 Acknowledgements

We thank [Time Series Library](https://github.com/thuml/Time-Series-Library) and [Koopa](https://github.com/thuml/Koopa) for their valuable resources.

## ✍️ Citation

If you use our work or are inspired by our work, please consider cite us:

```bibtex
@inproceedings{wang2026koopman,
  title={Koopman-Guided Diffusion for Probabilistic Time Series Forecasting},
  author={Wang, Haokai and Fang, Chang and Zhou, Wangqiu and Wang, Yufan and Song, Qi},
  booktitle={Proceedings of the 35th ACM International Conference on Information and Knowledge Management},
  pages={4808--4819},
  year={2026}
}
```
