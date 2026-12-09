# Master Documentation & Journal Outline: Dynamic Sign Language Recognition on WL-BISINDO

**Project Title:** *Studi Komparatif Arsitektur Sekuensial Berbasis Keypoint (LSTM, Bi-LSTM, dan Transformer) untuk Pengenalan Bahasa Isyarat Indonesia Dinamis pada Dataset WL-BISINDO*  
**Program / Course:** Project Computer Vision — D4 Teknologi Rekayasa Perangkat Lunak (2026/2027)  
**Primary Reference:** [PANDUAN PROJECT COMPUTER VISION.pdf](./PANDUAN%20PROJECT%20COMPUTER%20VISION.pdf)  
**Execution Blueprint:** [LANGKAH_PEMBUATAN.md](./LANGKAH_PEMBUATAN.md)  
**Technical Docs:** [Dataset](./docs/01_DOKUMENTASI_DATASET.md) | [Model Selection](./docs/02_DOKUMENTASI_MODEL.md) | [Preprocessing](./docs/03_DOKUMENTASI_PREPROCESSING.md)

---

## 1. Core Thesis & Context

### Central Thesis
Dynamic word-level Indonesian Sign Language (BISINDO) recognition from RGB video can be formulated as a **spatio-temporal sequence classification problem** by decoupling visual spatial extraction (**MediaPipe Holistic** keypoint estimation) from temporal sequence modeling (**LSTM**, **Bi-LSTM**, and **Transformer Encoder**). Because the **WL-BISINDO** dataset contains 1,600 videos across 5 signers, keypoint-based representations are hypothesized to generalize better across unseen signers (*Signer-Independent*) and train more efficiently under a 1-month **Google Colab Pro** budget than end-to-end pixel-based video models.

### Variable Decomposition
- **Independent Variables (Controlled Comparison):**
  - Temporal architecture: `LSTM` (unidirectional baseline) vs. `Bi-LSTM` (bidirectional recurrence) vs. `Transformer Encoder` (global self-attention).
  - Evaluation protocol: *Signer-Dependent (SD)* vs. *Signer-Independent (SI)*.
- **Fixed / Controlled Variables:**
  - Input representation: `(T, 258)` normalized landmark tensor extracted via MediaPipe Holistic (33 Pose $\times$ 4 + 21 Left Hand $\times$ 3 + 21 Right Hand $\times$ 3).
  - Training budget: Identical data splits, random seeds, optimizer (`AdamW`), loss (`CrossEntropyLoss`), and early-stopping criteria.
- **Dependent Variables (Measured Outcomes):**
  - Classification performance: Accuracy, Macro F1-Score, Weighted F1-Score, Top-5 Accuracy, and per-class confusion patterns.
  - Computational efficiency: Parameter count, training time (Colab GPU), and inference latency (ms/video).

---

## 2. Evidence & Methodology Audit

### A. Dataset & Sampling Audit (`WL-BISINDO`)
- **Verified Specifications:** 1,600 RGB videos comprising 32 isolated word classes (glosses) $\times$ 10 repetitions $\times$ 5 signers (Banten regional variant), totaling ~2.16 GB on Kaggle with baseline code/splits at `AceKinnn/WL-BISINDO` (associated paper: *"Word-Level BISINDO: A Novel Video Indonesian Sign Language Dataset and Baseline Methods"*).
- **Class Balance:** Exactly 50 videos per class (perfectly balanced), removing class-imbalance bias at the dataset level.
- **Data Leakage Controls:** Splitting at the **frame level** is invalid because adjacent frames from the same video are highly correlated. The methodology enforces **video-level splitting** for *Signer-Dependent* and **subject-level splitting** for *Signer-Independent*. Feature standardization statistics (`mean`, `std`) are restricted strictly to the `train` split.

### B. Preprocessing & Feature Representation Audit
- **Spatial Extraction:** MediaPipe Holistic extracts 2D/3D coordinates (`x, y, z`) plus `visibility` (Pose), producing 258 features per frame when excluding the 468 Face landmarks.
- **Geometric Normalization:** Centering coordinates relative to the shoulder midpoint and scaling by shoulder width mitigates translation and camera-distance variance across signers.
- **Temporal Alignment:** Uniform temporal sampling to a fixed sequence length $T$ (planned: $T = 30$ or $45$) preserves start-to-end motion trajectories better than fixed-length prefix truncation.

### C. Model Comparison & Reproducibility Audit
- **Baseline Validity:** Unidirectional `LSTM` serves as an appropriate causal baseline; `Bi-LSTM` tests the empirical value of future-frame context in isolated word classification; `Transformer Encoder` tests global self-attention over fixed-length keypoint sequences.
- **Reproducibility Standards (per Guide Section 9):** All experiments require logged random seeds, fixed split manifests (`manifest.csv`), hyperparameter configs (`configs/`), and compute environment specs (Colab Pro GPU type, PyTorch/MediaPipe versions).

---

## 3. Blind Spots & Limitations

The team must explicitly account for and address the following methodological risks before and during experimentation:

1. **Small Subject Sample Size ($N = 5$ Signers):**
   - *Risk:* In a single fixed *Signer-Independent* split (e.g., 3 train / 1 val / 1 test), test accuracy depends heavily on the single held-out signer's signing speed, body proportions, and clothing/lighting.
   - *Mitigation:* If compute permits, run **5-Fold Leave-One-Signer-Out Cross-Validation (LOSO-CV)** rather than a single 1-signer test split, and report $\text{mean} \pm \text{std}$ across folds/seeds.
2. **Unverified Video Properties Prior to EDA:**
   - *Missing Evidence:* Actual frame rates (FPS), resolution consistency, min/max frame counts, and MediaPipe detection failure rates (e.g., due to fast motion blur or hand-over-hand occlusion) are **not yet verified**. Choosing $T = 30$ or $45$ before running `01_eda_and_split.ipynb` is an assumption that must be grounded in actual frame-count distributions.
3. **Omission of Non-Manual Signals (Facial Landmarks):**
   - *Unstated Assumption:* Excluding all 468 Face landmarks reduces noise and overfitting risk, but assumes none of the 32 WL-BISINDO glosses (especially wh-questions like *Apa, Siapa, Kapan, Di mana, Mengapa, Bagaimana*) rely on eyebrow/mouth cues for disambiguation.
   - *Mitigation:* Flag this as a limitation in the paper, or test a lightweight face-subset ablation (e.g., Pose+Hands vs. Pose+Hands+KeyFace).
4. **Capacity & Hyperparameter Sensitivity Across Model Families:**
   - *Risk:* Transformers have lower inductive bias than LSTMs and are sensitive to learning rate warmup, dropout, and head/layer counts on 1,600 samples. An untuned Transformer may underperform simply due to suboptimal regularization rather than architectural inferiority.
   - *Mitigation:* Tune regularization (`dropout`, `weight_decay`, `label_smoothing`) fairly on the `val` set for each architecture without touching `test`.
5. **External Generalizability:**
   - Results on WL-BISINDO (32 isolated words, Banten variant, controlled/semi-controlled recording) **cannot be generalized** to continuous sentence-level BISINDO, other regional dialects, or unconstrained wild environments.

---

## 4. Objective Synthesis

| Category | Current Status | Notes for Team Alignment |
| :--- | :--- | :--- |
| **Verified Facts** | Confirmed | WL-BISINDO has 1,600 videos, 32 balanced classes, 5 signers (Banten); project aligns with Guide Sections 3–10 (*Comparative Study*, anti-leakage, Colab Pro workflow). |
| **Pending Empirical Verification** | Blocked until Notebook `01` & `02` | Exact video resolution, FPS, frame-length distribution, optimal $T$, and MediaPipe missing-keypoint rate (`0.0`-padding frequency). |
| **Test Hypotheses (Not Proven Claims)** | Blocked until Notebook `03` & `04` | Whether Bi-LSTM outperforms LSTM; whether Transformer outperforms or overfits relative to Bi-LSTM on 1,600 samples; inference latency trade-offs. |

---

## 5. Journal Paper Outline (Aligned with Guide Section 9 & 11)

Use this structure when writing the final scientific paper in `paper/`:

1. **Title & Abstract**
   - Concise summary of the problem (dynamic BISINDO recognition), dataset (WL-BISINDO, 1,600 videos), pipeline (MediaPipe Holistic + LSTM/Bi-LSTM/Transformer), evaluation protocol (SD & SI), and key empirical findings (populated after `04_evaluate_and_plots.ipynb`).
2. **Introduction**
   - Problem statement: why dynamic sign language requires spatio-temporal modeling over static image classification.
   - Research gap: limited fair, reproducible comparisons of sequential keypoint architectures on Indonesian word-level sign language under strict signer-independent evaluation.
   - Research Questions (RQ1: Accuracy/F1, RQ2: Efficiency, RQ3: Error/Confusion analysis).
3. **Related Work**
   - Review prior work on: (a) WL-BISINDO and Indonesian SLR, (b) Keypoint-based vs. 3D-CNN video SLR, (c) RNN/LSTM/Bi-LSTM vs. Transformer sequence modeling.
4. **Methodology**
   - **Dataset & Splitting:** WL-BISINDO specs (`docs/01`), *Signer-Dependent* vs. *Signer-Independent* / LOSO-CV split strategy preventing data leakage.
   - **Preprocessing & Feature Extraction:** Uniform temporal sampling ($T$ frames), MediaPipe Holistic 258-feature vector, missing-frame handling, and shoulder-relative normalization (`docs/03`).
   - **Model Architectures:** Structural details and parameter counts of LSTM, Bi-LSTM, and Transformer Encoder (`docs/02`).
   - **Experimental Setup:** Hardware (Colab Pro GPU), software versions, hyperparameters, random seeds, and evaluation metrics.
5. **Results & Discussion**
   - **Quantitative Comparison:** Table from `results/metrics/comparison_results.csv` (Accuracy, Macro F1, Top-5, Params, Train Time, Inference ms/video).
   - **Learning Dynamics:** Training/validation curves from `results/plots/` analyzing convergence and overfitting.
   - **Error & Qualitative Analysis:** Confusion matrices identifying confused sign pairs (e.g., similar handshapes or directional motion) and comparing how Bi-LSTM/Transformer handle them vs. LSTM.
   - **Comparison with Prior Work:** Contextualize findings against the original WL-BISINDO baseline paper (noting any differences in split/protocol).
6. **Limitations & Conclusion**
   - Direct answers to RQ1–RQ3 grounded strictly in observed metrics.
   - Explicit limitations (5 signers, isolated words only, Banten variant, exclusion of facial landmarks) and concrete future work (e.g., ST-GCN, LOSO-CV, non-manual facial features).
7. **References & Academic Integrity**
   - Mandatory citations for WL-BISINDO dataset/paper, MediaPipe, PyTorch/TensorFlow, and all literature reviewed (Guide Section 12).
