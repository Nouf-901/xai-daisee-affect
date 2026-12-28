# xai-daisee-affect

Code for the paper:

> **XAI-Guided Emotion Detection for Adaptive Learning: When Does Explanation-Guided Feature Selection Help?**
> Nouf R. Alghamdi and Mohammed Basheri, King Abdulaziz University.

The study adapts the Integrated Gradients (IG)-based landmark-selection approach of Di Luzio et al. (2025) to DAiSEE. It detects boredom, low engagement, confusion and frustration as binary states. Each IG-selected subset is compared with a random subset of equal size. On facial features, IG is also compared with three simple selection methods: mutual information, L1-regularised logistic regression and univariate AUC.

## Data

The DAiSEE dataset (Gupta et al., 2018) is **not included** in this repository. Please request it from its authors: https://people.iith.ac.in/vineethnb/resources/daisee/

The notebooks were run on Kaggle (NVIDIA Tesla T4 GPUs; Python 3.13, TensorFlow 2.21, MediaPipe 0.10.35). Input paths follow Kaggle's `/kaggle/input/...` layout. To run them elsewhere, change these paths.

Some notebooks contain code comments in Arabic.

## Notebooks

All notebooks are in the root of this repository. They are listed below in the order they were run. Several notebooks have numbered copies (`-2`, `-3`, ...). These copies run the same code for a different affective state or a different set of seeds, because the runs were split to fit Kaggle's time limits.

### 1. Data and landmark extraction
| Notebook | Purpose |
|---|---|
| `daisee.ipynb` | Data audit and extraction of the 468 MediaPipe face-mesh landmarks (30 frames per clip) |
| `daisee-training.ipynb` | Merging extracted features with labels; checks of the official split |

### 2. Landmark pipeline (T-EMO)
| Notebook | Purpose |
|---|---|
| `daisee-temo-baseline.ipynb` | First T-EMO baseline on all 468 landmarks |
| `daisee-temo.ipynb`, `-2`, `-3` | T-EMO training runs on all 468 landmarks |
| `daisee-xai.ipynb` | Integrated Gradients on T-EMO and landmark ranking |
| `daisee-grid-per-state.ipynb` | Choice of subset size K per state on validation data |
| `daisee-reduction.ipynb` to `-8` | IG top-K vs. random K landmarks (one state and set of seeds per notebook) |
| `daisee-test.ipynb` to `-4` | Final test evaluation per state (all landmarks, IG top-K, random K) |
| `daisee-h3.ipynb`, `daisee-h3-ig.ipynb` | IG ranking stability across seeds |
| `daisee-analysis.ipynb` | Aggregation of landmark results and statistical tests |
| `daisee-efficiency-fix.ipynb` | Parameter count and inference speed of the trained models |

### 3. Follow-up experiments on landmarks
| Notebook | Purpose |
|---|---|
| `daisee-imp1-calibration.ipynb` | Threshold tuning on validation data, calibration and performance by gender |
| `daisee-imp2-consensus.ipynb` | Consensus IG ranking from five models |
| `daisee-imp3-diverse.ipynb` | Redundancy-aware landmark selection |
| `daisee-imp4-channels.ipynb` | x-only and y-only coordinates |
| `daisee-imp5-architecture.ipynb` | Model size and explanation stability |

### 4. Facial-feature pipeline
| Notebook | Purpose |
|---|---|
| `daisee-imp6a-extract.ipynb` | Extraction of 51 blendshape coefficients and 6 head-pose values |
| `daisee-imp6b-face.ipynb` | Facial-feature detector, redundancy analysis and IG ranking (`face_ig_ranking.csv`) |
| `daisee-imp8-confirm.ipynb` | Confirmation of IG vs. random with five new seeds (seeds 5–9) |
| `daisee-imp13-selection-baselines.ipynb` | IG vs. mutual information, LASSO, univariate AUC and random selection (10 seeds) |

### 5. Feedback and statistical analyses
| Notebook | Purpose |
|---|---|
| `daisee-imp7-feedback.ipynb` | Rule-based feedback policy with the facial-feature detectors |
| `daisee-imp9-feedback-policy.ipynb` | Alternative feedback-policy configurations |
| `daisee-imp10-per-state.ipynb` | Per-state diagnostic analyses |
| `daisee-imp11-subject-bootstrap.ipynb` | Subject-level bootstrap confidence intervals |
| `daisee-imp12-effect-sizes.ipynb` | Effect sizes, Holm correction, seed-level tests, gender permutation test and label-permutation sanity check |

## Citation

If you use this code, please cite the paper (citation details will be added after publication).

## License

MIT License. See `LICENSE`.
