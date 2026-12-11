# Human Activity Recognition with Neural Networks

![Python](https://img.shields.io/badge/Python-3-blue) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-blue) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)

**Deep Learning Project 3 | AI Use Cases**  
SRH University of Applied Sciences, Leipzig | December 2026

## Project overview

Can smartphone sensor features reliably identify everyday human activities for people the model has never seen? This project compares classical machine learning with a fully connected neural network on the UCI Human Activity Recognition (HAR) dataset. The objective is not simply to maximize accuracy, but to evaluate predictive performance, generalization, computational cost and potential deployment constraints.

**Key result:** SVM achieved the highest official test accuracy (94.37%), while the selected neural network achieved 93.18% and offered a substantially smaller saved inference package and faster batched prediction in the recorded CPU experiment.

## 1. Dataset and exploratory analysis

| Dataset property | Value |
|---|---:|
| Observations (sensor windows) | 10,299 |
| Participants | 30 |
| Input features per window | 561 |
| Activity classes | 6 |
| Sampling rate | 50 Hz |
| Window duration / overlap | 2.56 s / 50% |

Activities: walking, walking upstairs, walking downstairs, sitting, standing and lying down. Features are already extracted and normalized in the supplied dataset: 265 time-domain, 289 frequency-domain and 7 angle features. Participants were aged 19–48; the study used a waist-mounted smartphone. No additional resampling was applied because the classes were reasonably balanced. Original training feature checks found no missing or infinite values, constant columns or exact duplicate feature rows. Redundant columns were investigated and all 561 inputs retained initially.

### Leakage-aware split

| Partition | Windows | Participants | Purpose |
|---|---:|---:|---|
| Training | 5,800 | 17 | Fit models |
| Validation | 1,552 | 4 | Choose settings and checkpoints |
| Official test | 2,947 | 9 | Final evaluation |

The official train/test division was preserved. Validation participants 17, 25, 26 and 30 were selected from the original training pool using seed 42. There is no participant overlap; IDs are excluded from predictors. Any fitted preprocessing is learned only from training data. The official test labels are used for descriptive dataset counts and final evaluation, not model selection or tuning.

![Original training class distribution](results/figures/task1_class_distribution.png)

## 2. Classical baselines

Dummy predicts the most frequent training class (lying down). Random Forest (100 trees, Gini criterion) is a practical tabular baseline; SVM (RBF kernel, C=1, gamma=scale) handles nonlinear boundaries in high-dimensional feature space. These standard configurations were not hyperparameter-tuned. No additional scaling, PCA or resampling was applied to the baseline inputs.

| Model | Validation accuracy | Correct / 1,552 | Macro F1 |
|---|---:|---:|---:|
| Dummy | 18.69% | 290 | 5.25% |
| Random Forest | 89.82% | 1,394 | 88.89% |
| SVM | **93.88%** | **1,457** | **93.37%** |

## 3. Sanity checks

The diagnostic network is a shallow dense architecture with 561 inputs, 64 ReLU hidden units and six output logits. He initialization is used in the hidden layer, Glorot in the output layer, and Adam with learning rate 0.001. Sparse categorical cross-entropy handles softmax internally (`from_logits=True`); labels are mapped from 1–6 to 0–5.

- Uniform expected cross-entropy: ln(6) = 1.7918. Observed initial loss: 1.9848; independent computation matches. Forced uniform logits recover the theoretical loss.
- Five-epoch learning check: training loss 1.9848 → 0.0900, validation accuracy 16.43% → 93.30%.
- Deliberate memorization: 30 training examples (five per activity), 200 epochs; first 100% accuracy at epoch 33, final loss 0.0084. This verifies learning capacity, not generalization.
- Both hidden and output layers receive finite nonzero gradients and their weights change. No test tuning occurs.

![Diagnostic learning curves](results/figures/task3_five_epoch_learning.png)

## 4. Controlled neural network experiments

Each experiment starts with fresh weights, uses the same grouped partitions, 15 epochs and batch size 64. One major design choice changes relative to A.

| Experiment | Modification | Parameters | Best epoch | Val. accuracy | Val. loss |
|---|---|---:|---:|---:|---:|
| A | 561 → 64 → 6 | 36,358 | 11 | **94.59%** | **0.1821** |
| B | Add 32-unit hidden layer | 38,246 | 14 | **94.59%** | 0.1985 |
| C | 20% dropout | 36,358 | 14 | 94.14% | 0.1840 |
| D | Learning rate 0.0003 | 36,358 | 15 | 92.65% | 0.2217 |
| E | PCA, 65 components | 4,614 | 10 | 92.72% | 0.2004 |

PCA retains 95.01% of training variance, not necessarily predictive information. It reduces neural-network parameter count by 87.3% but costs 1.87 percentage points of validation accuracy relative to A. Model A is selected by validation accuracy, then lower validation loss and fewer parameters. Its epoch-11 checkpoint is frozen before official testing. These are single-run comparisons, not evidence that these hyperparameters are universally optimal.

![Neural experiment comparison](results/figures/task4_experiment_comparison.png)

## 5. Final evaluation

All four frozen models predict the same 2,947 official test windows. Macro F1 gives each activity equal weight. Undefined precision, recall and F1 are set to zero.

| Model | Test accuracy | Macro F1 | Correct | Errors |
|---|---:|---:|---:|---:|
| Dummy | 18.22% | 5.14% | 537 | 2,410 |
| Random Forest | 92.03% | 91.71% | 2,712 | 235 |
| SVM | **94.37%** | **94.20%** | **2,781** | **166** |
| Neural Network A | 93.18% | 93.00% | 2,746 | 201 |

![Official test confusion matrices](results/figures/task5_test_confusion_matrices.png)

SVM makes 35 fewer errors than NN A. Selection is not revised using official test outcomes.

### Computational comparison

| Measurement | Random Forest | SVM | NN A |
|---|---:|---:|---:|
| Training (s) | 27.072 | 0.906 | 15.027 |
| Batch prediction (ms/row) | 0.117213 | 0.625971 | 0.004037 |
| Single-window prediction (ms) | 17.3456 | 0.7121 | 2.1962 |
| Saved inference package (KiB) | 4,814.79 | 8,431.63 | 156.63 |

NN A's saved package is 98.14% smaller than SVM and its batch prediction is approximately 155× faster. SVM is about 3.08× faster for a single window. These timings are recorded CPU measurements, not mobile benchmarks: median of five warmed batch runs and 20 warmed single-window runs; classical native thread pools limited to one, neural CPU threading may differ. Training timing includes neural validation/checkpoint overhead. Serialized size excludes runtime memory and app size; different serialization formats are used.

## 6. Generalization to unseen people

NN A accuracy varies from 86.73% (participant 10) to 98.78% (participant 13). Its mean participant accuracy is 93.06% and population standard deviation 4.79 percentage points. Overall accuracy weights observations; the participant mean weights people equally. SVM demonstrated stronger consistency in the nine-person test sample. A random-row split demonstration produced overlap of all 21 original training participants, versus zero in the grouped split; no model was trained or scored on that illustrative split.

![Participant-level accuracy](results/figures/task6_participant_accuracy.png)

## 7. Error analysis and feature-group sensitivity

Walking downstairs is the hardest activity for NN A (64/420 errors, 15.24%); 53 were predicted as upstairs. Sitting/standing confusions account for 82 errors combined. 198 of 201 errors occur within the same broad dynamic or stationary category. Similar activity patterns are plausible explanations, not proven causes.

A separate validation-only experiment masks one feature group at a time by replacing its features with training means, without deleting columns or retraining. The original validation accuracy is 94.59%.

| Group | Feature count | Accuracy drop (pp) |
|---|---:|---:|
| Body acceleration | 290 | 31.51 |
| Gravity acceleration | 53 | 21.46 |
| Gyroscope | 211 | 6.96 |
| Angles | 7 | 0.26 |

![Feature-group sensitivity](results/figures/task7_feature_group_influence.png)

Group masking indicates model sensitivity under this intervention, not causal importance. Group sizes, correlations and artificial masked inputs limit interpretation.

## 8. Deployment and monitoring proposal

A potential on-device system would reproduce the original 50 Hz sensor processing, 2.56-second windows with 50% overlap (new window every 1.28 s), and 561-feature extraction before inference. NN A is a storage-efficient pilot candidate; SVM remains the predictive and single-window benchmark. The notebook proposes monitoring sensor quality, input and prediction drift, uncertainty, labeled accuracy/Macro F1, latency, RAM and energy. A five-percentage-point performance decrease is a proposed investigation trigger, not a validated production threshold. Collect consented labeled examples if retraining is required, validate independently, and provide an unknown/abstain fallback when appropriate.

No mobile app, raw-signal feature extractor, live monitoring or mobile conversion was implemented. Test additional participants, ages, phone placements and devices; measure actual end-to-end mobile latency and battery use before deployment.

## Conclusion

Deep learning did not outperform SVM in predictive accuracy for these engineered tabular features. Its smaller saved model and batch throughput provide a potential practical advantage. Participant-based splitting, sanity checks and controlled architecture experiments are central to a credible comparison. The preferred model depends on the application requirements, and further independent validation is needed.

## Repository structure

```text
human-activity-recognition-deep-learning/
├── README.md
├── HAR_Deep_Learning_Project.ipynb
├── requirements.txt
├── .gitignore
├── data/README.md
├── results/
│   ├── README.md
│   ├── figures/
│   └── tables/
├── documentation/
│   ├── REPRODUCIBILITY.md
│   └── CONTRIBUTIONS.md
└── presentation/HAR_Final_Presentation.pptx
```

The notebook contains all eight tasks with the original executed outputs. The figures and tables are extracted from those saved outputs, not newly computed. See [results](results/README.md) for provenance and [reproducibility](documentation/REPRODUCIBILITY.md) for setup details.

## Run the project

**Google Colab (recommended):** Download the repository, open `HAR_Deep_Learning_Project.ipynb` in Colab, choose a CPU runtime, and run all cells from top to bottom. Upload the original course ZIP when prompted. Keep its exact filename `human+activity+recognition+using+smartphones.zip`; do not extract it first. Download the generated `task*_outputs` directories if needed.

**Local Jupyter:** Download or clone the repository. Place the original ZIP beside the notebook. Use a fresh supported Python environment (Python 3.11 suggested).

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open the notebook and run from top to bottom using the new environment. The notebook uses the TensorFlow backend in the recorded run and includes its own `%pip` setup. If a local run cannot find the ZIP, it will try a Colab-only upload function; place the ZIP correctly before running locally. Exact original package versions are not available in the saved outputs; the dependency file is intentionally unpinned. See the reproducibility notes before rerunning.

## Team and contributions

- Gowtham Kumar Rajasekaran
- Additional team members: confirm names and actual contributions before submission.

See [contribution record](documentation/CONTRIBUTIONS.md). Do not attribute work to people without their confirmation.

## Reference

Reyes-Ortiz, J. L., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository. [Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | [DOI](https://doi.org/10.24432/C54S4K).

Academic project for AI Use Cases at SRH University of Applied Sciences, Leipzig. No separate software license is declared pending team agreement; the original dataset retains its own terms.
