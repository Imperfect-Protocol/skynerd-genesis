# Stage A pretraining report

## PitchClass

- dataset version: `d4516051f52a86f8`
- model version: `mlp-pitchclass-v1`
- split by episode: train=1920, validation=480, test=480
- validation accuracy: 0.775
- test accuracy: 0.767
- test macro F1: 0.752
- test calibration error (ECE): 0.165

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| strong nose-down | 0.893 | 1.000 | 0.944 | 109 |
| nose-down | 0.846 | 0.611 | 0.710 | 36 |
| slight down | 0.950 | 0.633 | 0.760 | 30 |
| level | 0.774 | 0.923 | 0.842 | 26 |
| slight up | 0.658 | 1.000 | 0.793 | 48 |
| nose-up | 1.000 | 0.274 | 0.430 | 117 |
| strong nose-up | 0.648 | 1.000 | 0.786 | 114 |

## BankClass

- dataset version: `99e13f606d1cefee`
- model version: `mlp-bankclass-v1`
- split by episode: train=1920, validation=480, test=480
- validation accuracy: 0.813
- test accuracy: 0.902
- test macro F1: 0.676
- test calibration error (ECE): 0.066

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| steep left | 0.000 | 0.000 | 0.000 | 0 |
| moderate left | 0.810 | 1.000 | 0.895 | 17 |
| shallow left | 0.789 | 0.789 | 0.789 | 19 |
| wings level | 0.500 | 0.714 | 0.588 | 14 |
| shallow right | 0.895 | 0.548 | 0.680 | 31 |
| moderate right | 0.703 | 0.970 | 0.815 | 66 |
| steep right | 1.000 | 0.931 | 0.964 | 333 |
