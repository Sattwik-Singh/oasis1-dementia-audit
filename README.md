# OASIS-1 Dementia Staging Audit

Evaluation, data-leakage, slice-position, and confound-probe audit of a 2D ResNet18 dementia classifier on the Kaggle OASIS-1 MRI slice dataset.

**Author:** Sattwik Singh (`2025EE12100`, `ee1252100@iitd.ac.in`), Department of Electrical Engineering, IIT Delhi

---

## Summary of Findings

1. **Subject-level leakage inflates performance by ~0.49 Macro-F1.**
   A random slice-level split puts all 347 subjects into train, validation, and test simultaneously, yielding a subject-level Macro-F1 of `1.000 ± 0.000` over 3 seeds. Enforcing zero patient overlap via `StratifiedGroupKFold` drops subject-level performance to `0.508 ± 0.065` Macro-F1 (`0.508 ± 0.067` Balanced Accuracy, `0.792 ± 0.017` Accuracy vs. `0.767` majority-class baseline).

2. **Anatomical signal peaks in central slices (128–132).**
   Evaluating the Seed 0 subject-split model by slice index (`100` to `160`, stride 4) shows flat performance (`0.37–0.45` Macro-F1) across inferior and superior slices, with a peak at slice `128` (`0.640` Macro-F1, `0.584` Balanced Accuracy) and slice `132` (`0.595` Macro-F1, `0.553` Balanced Accuracy), corresponding to the lateral ventricles and medial temporal lobe.

3. **A 7-feature linear confound probe matches ResNet18 on Seed 0.**
   A balanced logistic regression trained only on outer-border intensity, global slice intensity, and head mask area/centroid reaches `0.497` Balanced Accuracy and `0.449` Macro-F1 on the Seed 0 subject-level test set—comparable to the full ResNet18 (`0.432` Balanced Accuracy, `0.433` Macro-F1 on the same split, within the ~0.07 split-noise margin).

| Split / Model | Eval Level | Accuracy | Balanced Acc | Macro-F1 |
| :--- | :--- | :---: | :---: | :---: |
| Majority baseline (ND) | Subject | 0.767 | 0.333 | 0.289 |
| Random slice split (3 seeds) | Slice | 0.985 ± 0.005 | 0.981 ± 0.003 | 0.975 ± 0.007 |
| Random slice split (3 seeds) | Subject | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| Subject-level split (3 seeds) | Slice | 0.765 ± 0.041 | 0.483 ± 0.049 | 0.484 ± 0.031 |
| Subject-level split (3 seeds) | Subject | 0.792 ± 0.017 | 0.508 ± 0.067 | 0.508 ± 0.065 |
| Confound probe (7 features, Seed 0) | Subject | 0.609 | 0.497 | 0.449 |

*Standard deviations are sample std (`ddof=1`) across seeds 0, 1, and 2.*

---

## Repository Structure

```text
.
├── oasis1_dementia_audit.ipynb   # Executed notebook with all 3 tasks and outputs
├── figures/
│   ├── task2_slice_position.png  # Per-slice-index performance curve (Seed 0)
│   └── task2_gradcam.png         # Grad-CAM overlays on slice 128 across classes
├── report.pdf                    # 3-page technical audit report
├── requirements.txt              # Python dependencies
└── README.md
```

---

## Dataset & Preprocessing Notes

* **Source:** [OASIS Alzheimer's Detection (Kaggle, `ninadaithal/imagesoasis`)](https://www.kaggle.com/datasets/ninadaithal/imagesoasis), derived from OASIS-1 (Marcus et al., 2007).
* **Integrity checks:** 86,437 JPEG slices across 347 unique subjects (`OAS1_XXXX`), 0 unparseable filenames, max 1 diagnosis label per subject, slice range `100–160` (median 244 slices/subject across repeat scans `mpr-1` to `mpr-4`).
* **Class merging (4 → 3):** Patient counts are 266 Non Demented (`ND`), 58 Very mild Dementia (`VMD`), 21 Mild Dementia, and 2 Moderate Dementia. Because 2 subjects cannot be split across train/val/test, Mild and Moderate are merged into Mild or worse (`MD+`, 23 subjects).
* **Strided subsampling:** Keeping `slice % 4 == 0` (16 of 61 slices per scan; 22,672 images total, ~3.8x reduction) reduces adjacent-slice redundancy while retaining all 347 subjects and uniform anatomical coverage.

---

## Reproducing the Experiments

### On Kaggle (Recommended)
1. Upload `oasis1_dementia_audit.ipynb` to Kaggle Notebooks.
2. Add the dataset **OASIS Alzheimer's Detection** (`ninadaithal/imagesoasis`).
3. Enable a **GPU accelerator** (T4) and **Internet** (to download pretrained `ResNet18_Weights.DEFAULT`).
4. Run all cells top-to-bottom (~25–30 minutes total on a Kaggle T4).

### Locally
```bash
pip install -r requirements.txt
```
Update `DATA_ROOT` in Cell 1 to point to your local `Data/` directory and execute the notebook.

---

## References
* Marcus, D. S., et al. (2007). Open Access Series of Imaging Studies (OASIS): Cross-sectional MRI data in young, middle aged, nondemented, and demented older adults. *Journal of Cognitive Neuroscience*, 19(9), 1498–1507.
* He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
* Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
* Wen, J., et al. (2020). Convolutional neural networks for classification of Alzheimer's disease: Overview and reproducible evaluation. *Medical Image Analysis*, 63, 101694.
