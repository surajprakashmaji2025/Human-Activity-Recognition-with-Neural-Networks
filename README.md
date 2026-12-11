# Human Activity Recognition with Neural Networks

**Deep Learning Project 3 – AI Use Cases**  
SRH University of Applied Sciences, Leipzig | December 2026

**Team:** Suraj Maji and Gowtham Rajasekaran

## 1. Project overview

The aim of this project is to recognize human activities using smartphone sensor data and compare classical machine learning with neural networks. We evaluate accuracy, consistency across unseen users, prediction speed and model size.

## 2. Dataset

We use the [UCI Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).

| Property | Value |
|---|---:|
| Observations | 10,299 |
| Participants | 30 |
| Features per observation | 561 |
| Activities | 6 |
| Sensor sampling rate | 50 Hz |
| Window duration | 2.56 seconds |
| Window overlap | 50% |

The six activities are walking, walking upstairs, walking downstairs, sitting, standing and lying down. The dataset already provides extracted and normalized features.

### Data splitting

| Partition | Observations | Participants |
|---|---:|---:|
| Training | 5,800 | 17 |
| Validation | 1,552 | 4 |
| Official test | 2,947 | 9 |

We split by participant rather than randomly by row to prevent the same person's observations appearing in different partitions. Participant IDs are not model inputs. The classes are reasonably balanced, so no resampling was needed. Model selection uses validation data; official test data is reserved for final evaluation.

## 3. Project workflow

| Task | What we did |
|---|---|
| 1. Data analysis | Checked class balance, feature distributions, data quality and participant overlap. |
| 2. Baselines | Compared Dummy Classifier, Random Forest and SVM. |
| 3. Sanity checks | Verified initial loss, learning, memorization of 30 examples and gradient updates. |
| 4. Neural network development | Tested five configurations, changing one major setting at a time. |
| 5. Evaluation | Compared accuracy, precision, recall, F1-score, confusion matrices and computational cost. |
| 6. Generalization | Compared performance across nine unseen participants. |
| 7. Error analysis | Investigated misclassified activities and feature-group sensitivity. |
| 8. Deployment | Proposed a mobile inference pipeline and monitoring plan. |

## 4. Models and selection

Random Forest was selected as a tabular-data baseline, while SVM with an RBF kernel was selected for high-dimensional features and nonlinear boundaries. The Dummy Classifier provides a reference without learning sensor patterns.

Our reference neural network uses 561 inputs, 64 hidden neurons with ReLU and six output scores. Sparse categorical cross-entropy handles Softmax internally. Adam is used with a learning rate of 0.001.

| Neural network | Change | Validation accuracy |
|---|---|---:|
| A | Reference network | **94.59%** |
| B | Additional 32-neuron hidden layer | 94.59% |
| C | 20% dropout | 94.14% |
| D | Lower learning rate (0.0003) | 92.65% |
| E | PCA (65 components) | 92.72% |

Model A was selected at epoch 11 because it matched B's accuracy with lower validation loss and fewer parameters (36,358). The selected checkpoint was frozen before official testing.

## 5. Final test results

| Model | Accuracy | Macro F1 | Correct / 2,947 |
|---|---:|---:|---:|
| Dummy Classifier | 18.22% | 5.14% | 537 |
| Random Forest | 92.03% | 91.71% | 2,712 |
| SVM | **94.37%** | **94.20%** | **2,781** |
| Neural Network A | 93.18% | 93.00% | 2,746 |

Macro F1 is the average F1-score across all six activities, giving each activity equal importance.

### Computational comparison

| Measurement | SVM | Neural Network A |
|---|---:|---:|
| Training time (seconds) | 0.906 | 15.027 |
| Batch prediction (ms/row) | 0.625971 | 0.004037 |
| Single-window prediction (ms) | 0.7121 | 2.1962 |
| Saved inference package (KiB) | 8,431.63 | 156.63 |

SVM achieved higher accuracy and faster individual predictions. Neural Network A had a 98.14% smaller saved package and approximately 155 times faster batch prediction in our CPU experiment. Timings and storage sizes depend on hardware, software and serialization format; these are not smartphone benchmarks.

## 6. Key findings and limitations

- Neural Network A passed the sanity checks, including memorizing all 30 selected training examples.
- Adding more layers did not improve validation accuracy in our experiment.
- SVM was more consistent across the nine unseen participants.
- Walking downstairs was the most difficult activity for Neural Network A, with a 15.24% error rate.
- Masking body acceleration on validation data caused the largest accuracy decrease (31.51 percentage points). This indicates model sensitivity, not causal importance.
- The dataset covers a limited group of participants and a specific phone placement. The proposed mobile deployment, drift monitoring and retraining strategy have not been implemented or tested on a smartphone.

## 7. Repository files

The project notebook contains the code, executed analysis, tables, graphs and experimental results for all eight tasks. The supporting files include the dependency list, documentation, extracted results and final presentation where uploaded.

- `HAR_Deep_Learning_Project.ipynb` – complete project notebook (use the actual uploaded notebook filename if different).
- `requirements.txt` – Python dependencies.
- `README.md` – project overview and instructions.
- `.gitignore` – local files excluded from version control.

## 8. How to run the project

### Google Colab (recommended)

1. Download the project notebook and open it in Google Colab.
2. Select a CPU runtime.
3. Obtain the original course dataset ZIP named `human+activity+recognition+using+smartphones.zip`.
4. Run all cells in order and upload the ZIP when prompted. Do not extract the original course ZIP before uploading.
5. Review the generated results and plots.

If the dataset ZIP is not included in the repository, use the official UCI dataset link above or the original course archive. If using a differently packaged UCI download, ensure the ZIP has a single dataset folder containing `features.txt`, `features_info.txt`, `activity_labels.txt`, `README.txt`, and the original `train/` and `test/` folders. Repackage if necessary and use the exact ZIP filename above.

### Local Jupyter

Place the dataset ZIP beside the notebook before running. Install the dependencies in a fresh Python environment (Python 3.11 recommended):

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open the notebook and run the cells in order. Exact original Colab dependency versions were not recorded, so results and timings may vary.

## 9. Conclusion

SVM achieved the best predictive performance. The neural network offers a smaller saved model and faster batch predictions, making it a candidate for further mobile testing. The best model depends on the application's requirements, not accuracy alone.

## Reference

Reyes-Ortiz et al. (2013). *Human Activity Recognition Using Smartphones*. UCI Machine Learning Repository. [DOI: 10.24432/C54S4K](https://doi.org/10.24432/C54S4K).
