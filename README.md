# PneuNet 🫁 — Pneumonia Detection from Chest X-Rays

**Detecting pneumonia from chest X-ray images using transfer learning with ResNet-18.**

An end-to-end deep-learning project: from data exploration and a from-scratch baseline, through a
controlled transfer-learning experiment, to an honest held-out evaluation with interpretability and
failure analysis.

📄 **[Read the full detailed report (PDF)](report/PneuNet_Report.pdf)** · 📓 **[Open the notebook](notebooks/pneunet.ipynb)**

---

## 🎯 Results at a glance

| Model / stage | Result | Takeaway |
|---|---|---|
| Dumb "always pneumonia" | 0.625 test acc | accuracy alone can mislead |
| Small CNN from scratch | 0.881 val, unstable | weak without pre-training |
| ResNet-18 frozen (3 seeds) | 0.947 ± 0.010 | borrowed features beat the baseline |
| **ResNet-18 last block (3 seeds)** | **0.990 ± 0.0016** | **champion** (Occam's razor over full) |
| ResNet-18 full (3 seeds) | 0.988 ± 0.0033 | ties last-block within noise |
| Grad-CAM audit | lungs hot, markers cold | no shortcut learning found |
| **Champion on held-out test** | **0.811 acc, AUC 0.956** | features survived shift, threshold did not |

---

## 🔬 What this project does

A model that looks at a chest X-ray and classifies it as **NORMAL** or **PNEUMONIA** — built and
evaluated with proper scientific rigor:

1. **Data exploration** — class imbalance, a broken official validation set, and a dumb baseline.
2. **Data pipeline** — resize, normalize, augment, and a custom **stratified** train/validation split.
3. **Baseline** — a small CNN trained from scratch (the control experiment).
4. **Core experiment** — **frozen vs last-block vs full** fine-tuning of ResNet-18, **3 seeds each**,
   reported as **mean ± std**.
5. **Class-imbalance strategies** — none vs class weights vs oversampling.
6. **Grad-CAM interpretability audit** — does the model read lungs, or cheat on confounders?
7. **Final test evaluation** — the held-out test set, opened exactly once.
8. **Post-hoc follow-up** — testing the hypothesis the failure analysis generated.
9. **Conclusions, limitations, and future work.**

---

## 📊 Selected figures

**Class imbalance in the dataset**
![Class imbalance](figures/fig01_cell3.png)

**Controlled comparison — frozen vs last-block vs full (mean ± std over 3 seeds)**
![Frozen vs fine-tuned](figures/fig04_cell15.png)

**Grad-CAM — the model attends to lung fields, not markers**
![Grad-CAM](figures/fig06_cell21.png)

**Held-out test — confusion matrix and ROC curve**
![Test evaluation](figures/fig09_cell24.png)

---

## 🧠 Key findings

- **Transfer learning decisively beats from-scratch training.** Even a fully-frozen ResNet-18 (training
  only ~0.009% of its parameters) beat the from-scratch baseline — borrowed ImageNet features are powerful.
- **Last-block fine-tuning is the sweet spot.** It matched full fine-tuning's accuracy with roughly half the
  variance and far fewer trainable parameters — selected as champion by **Occam's razor**.
- **Strong features absorb class imbalance in-distribution.** Explicit fixes (class weights, oversampling)
  barely changed validation results — but the bias was hidden, not gone.
- **The deepest result is honest generalization.** On the held-out test set accuracy fell to 0.811, but
  **AUC held at 0.956** — the model's *ranking* survived distribution shift; only the **decision threshold**
  was misplaced (a cheap, correctable fix). The model **fails safe**, over-calling pneumonia rather than
  missing sick patients.

---

## 🗂️ Repository structure

```
PneuNet/
├── README.md
├── requirements.txt
├── LICENSE
├── notebooks/
│   └── pneunet.ipynb          # the full end-to-end notebook (with saved outputs)
└── figures/                   # key result figures
```

---

## ▶️ How to run

The notebook is designed for a GPU environment (developed on Kaggle with a T4 GPU).

1. Get the dataset: **[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)**.
2. Open `notebooks/pneunet.ipynb` in a GPU runtime (Kaggle / Colab / local CUDA).
3. Ensure internet is enabled (it downloads pre-trained ResNet-18 ImageNet weights).
4. **Run All.** Total runtime ≈ 90 minutes (15 model trainings across 3 seeds).

> Note on reproducibility: seeds are fixed, but GPU parallelism introduces small run-to-run variation —
> which is precisely why all headline claims use 3 seeds with mean ± std.

---

## 🛠️ Tech stack

PyTorch · torchvision · scikit-learn · NumPy · Matplotlib · PIL

---

## 🔮 Future work

- **Threshold calibration** on a sample from the target distribution (the principled fix for the test-set
  threshold shift).
- **Patient-level splitting** to eliminate leakage and make validation predictive of test performance.
- A second architecture (e.g. DenseNet-121) as a robustness check.
- External validation on an adult cohort.

---

## 👤 Author

**Abdul Kalam Azad**

Built end to end — data analysis, modeling, evaluation, interpretability, and write-up.
