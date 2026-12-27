# Symmetric ResNet-34 U-Net v2

V1 stays the default. To train the candidate with ImageNet weights, pass
`TrainingConfig(architecture="siamese_unet_v2", pretrained_encoder=True, validation_only=True)`
to `run_training_pipeline`. Initial training needs the torchvision weights available.
For offline inference use `load_siamese_checkpoint(path, device="cpu")`.
The loader restores the saved weights without fetching ImageNet weights.
Legacy bare state dictionaries and unversioned v1 wrappers still load.
V2 requires `architecture="siamese_unet_v2"` and a boolean `align` field.
Unknown architectures and incompatible model versions fail explicitly.
Missing torch or torchvision leaves the RGB fallback available.

Supply aligned RGB floats in [0, 1]. V2 normalizes the stacked dates once,
then shares one encoder pass. Each scale mixes absolute differences, products
and means with channel attention. Parallel dilated convolutions provide context.
The last decoder stage uses the absolute differences of RGB and excess green
(2G − R − B) at input resolution. Scores are uncalibrated.

## Paired validation replay for #143

The CPU replay used all 49 native 480×480 validation pairs in the pinned
232/49/53 split. Each checkpoint independently maximized pooled pixel F1 over
1,001 inclusive float32 cutoffs from 0 to 1, preferring higher cutoffs on ties.
The 53 test pairs were excluded from scoring.

| Model | Parameters | Cutoff | F1 | IoU | Precision | Recall | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen v1 | 24,521,697 | 0.607 | 0.511839 | 0.343941 | 0.522300 | 0.501789 | 0.011459 |
| Candidate v2 | 23,358,537 | 0.410 | 0.559877 | 0.388770 | 0.603250 | 0.522322 | 0.008577 |

V2 detected 143,649 of 275,020 changed pixels against 138,002 for v1.
False positives fell from 126,218 to 94,476. Recall fell in groups 08 and 11.
Group 25 also had slightly lower F1. All groups use the pooled cutoff for each model.

| Linked group | V1 recall | V2 recall | V1 F1 | V2 F1 |
| --- | ---: | ---: | ---: | ---: |
| 08 | 0.221285 | 0.193520 | 0.130446 | 0.215946 |
| 11 | 0.362374 | 0.356550 | 0.452086 | 0.461468 |
| 22 | 0.711316 | 0.819366 | 0.749808 | 0.770463 |
| 23 | 0.801454 | 0.860573 | 0.668200 | 0.672678 |
| 25 | 0.836354 | 0.868689 | 0.694503 | 0.691032 |

The existing pretrained candidate used augmentation, batch BCE/Dice, seed 42,
batch size 4, mixed precision and no moment alignment. Validation selected epoch
15 of 18. Its original CUDA run recorded F1 0.559853 at 0.411. The table uses a
fresh CPU replay of both checkpoints with PyTorch 2.6.0, batch size 1 and six threads.
Architecture and training changed together. These validation results cannot
isolate the effect of the decoder or establish held-out performance.

## Reproduce with local weights

Use the [frozen v1 checkpoint digest](forest_change_v1.json) and v2 SHA-256
`037c93959d69568a0ef9558a5aa3f4ea8c4f9069552e653a08510edc86446548`.
Weights and imagery stay outside Git.

~~~sh
python -m scripts.validate_siamese datasets/Forest-Change/Forest-Change-dataset.zip build/ml_benchmark/siamese_p3t4.pt build/v2/selected.pt
python -m unittest discover -s tests -p "test_siamese*.py" -v
~~~
