# Which hospitals should join? Quality control in medical federated learning

Detecting hospitals with bad data **without seeing their data**. Mini-project, National Engineering School of Tunis (ENIT), by Wael Hammali. Professor: Dr. Imen Boudali.

## Problem
In federated learning, hospitals train a shared model and never share patient records. So nobody can check whether a hospital's data is wrong. A hospital cannot detect it alone either: with a faulty device, one hospital still scored 99.2% accuracy on its own test set.

## Method
1. **Train in place:** each hospital trains alone on its own patients.
2. **Peer review:** the other hospitals test its model on their patients and share only an AUC score. The median is its peer score.
3. **Quality weight:** how far the peer score is above a coin flip, compared with the typical hospital.
4. **Compare:** FedAvg with every hospital (A), weak hospitals removed (B), quality-weighted (C).

**Data:** Kaggle Cardiovascular Disease dataset, 68,608 patients after cleaning, split into 10 simulated hospitals (Dirichlet, alpha = 1). Three hospitals get a hidden problem: reversed diagnoses, mixed-up records, or a faulty device.
**Model:** neural network 16-64-32-1 in PyTorch, FedAvg, 30 rounds.

## Results (mean ± std over 3 runs, clean test patients, %)

| Model | Accuracy | Recall | F1 | AUC |
|---|---|---|---|---|
| A: all hospitals | 64.7 ± 9.8 | 47.3 ± 33.9 | 47.6 ± 32.9 | 79.1 ± 0.5 |
| B: weak eliminated | 69.4 ± 4.2 | 70.6 ± 16.3 | 69.1 ± 2.6 | 79.8 ± 0.2 |
| **C: quality-weighted** | **71.7 ± 0.9** | 66.4 ± 11.8 | 69.5 ± 3.4 | 79.7 ± 0.4 |
| Ideal (hidden truth) | 72.5 ± 0.6 | 64.1 ± 7.7 | 69.5 ± 3.0 | 79.7 ± 0.3 |

Detection: 9 of 9 bad hospitals found, 1 of 21 good hospitals removed by mistake.

## Limits
- Hospitals are simulated from one dataset, with only 3 runs.
- With 0 or 1 bad hospital, quality weighting gives no gain over plain FedAvg.
- A dishonest hospital could lie in its reviews.
- Not yet compared by experiment with Krum or FLTrust.

## Run
Download `cardio_train.csv` from the Kaggle dataset `sulianova/cardiovascular-disease-dataset`, then:

```bash
pip install numpy pandas matplotlib scikit-learn torch notebook
CARDIO_CSV=cardio_train.csv jupyter notebook
```

The slides are in the PDF of this repository.
