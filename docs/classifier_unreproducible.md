# Action classifier: not reproducible

The earlier prototype included a ResNet50 action classifier reported at **94.48%** accuracy. It was a teammate's component.

## Why it cannot be reproduced here

| Item | Status |
|---|---|
| Training data | The config points to the team's private dataset path (Fit3D plus a Kaggle workout set). |
| Local data | No Fit3D or Kaggle data is available. |
| Weights | `best_model.pth` (about 96 MB) is not included; retraining the backbone needs a GPU. |

## Position of this repository

- 94.48% is **not** a claim of this repository.
- The classifier code is not part of this repository. The alignment models are its core contribution.
- With GPU access and properly licensed Fit3D data, the classifier could be retrained on a separate branch and this note replaced by new numbers.

## Reproduction command

None. Any command claiming to reproduce the original classifier number is invalid.
