# How robust is PatchCore to lighting and rotation changes?

## Question
Does an anomaly detector that learns from clean "good" images still work when test images change in brightness or orientation, and does adding varied good images to training help?

## Method
- **Model:** a simplified PatchCore: ImageNet-pretrained ResNet18 features (layers 2 and 3), images at 256 x 256, and a random sample of up to 10,000 normal patches as memory.
- **Data:** MVTec AD, categories bottle, capsule and metal_nut.
- **Test changes:** brightness x0.5, x0.75, x1.25, x1.5 and rotation 5, 15 and 45 degrees (mirrored borders; masks rotated too).
- **Fix tried:** two changed copies of each good training image (brightness x0.6 or x1.4, rotation 10 or 35 degrees). These values are not among the test values.
- **Pass/fail cut-off:** the highest score among good images held out from training (every fifth image). Test images are not used to set it.

## Results
Image AUROC, mean of the three categories (1.0 is perfect, 0.5 is guessing):

| Test condition | Before | After |
|---|---|---|
| Clean | 0.97 | 0.94 |
| Brightness x0.5 | 0.94 | 0.93 |
| Brightness x0.75 | 0.97 | 0.94 |
| Brightness x1.25 | 0.90 | 0.93 |
| Brightness x1.5 | 0.90 | 0.95 |
| Rotation 5 degrees | 0.96 | 0.95 |
| Rotation 15 degrees | 0.92 | 0.94 |
| Rotation 45 degrees | 0.46 | 0.57 |

- A 45 degree rotation reduced ranking to about chance level.
- Strong brightening hurt mainly capsule (0.93 clean, 0.72 at x1.25 and x1.5). The fix raised this to 0.82 and 0.86.
- The fix was a trade-off: it lowered clean-image AUROC (capsule 0.93 to 0.85).
- A good ranking did not guarantee good decisions. Before the fix, every good bottle at x0.5 brightness was flagged, although AUROC was 0.97.
- After the fix, the cut-off became far too lenient: on clean images the mean share of defects missed rose from 27% to 69%, and every metal_nut defect was missed.

![Image AUROC before and after](chart.png)

## Limitations
- Three categories, one random seed and about 20 good test images per category, so small differences may be noise.
- A simplified model, so results are not comparable with published PatchCore scores.
- Mirrored borders add artificial content to rotated images, so the 45 degree drop mixes the effect of rotation with that of the border.
- The cut-off depends on a single highest score and is sensitive to outliers.
- Brightness and rotation are simulated, not captured with real lighting or camera changes.

## Next steps
Rotate without artificial borders (or mask them out), use a percentile-based cut-off chosen only on held-out good images, and repeat across several seeds.

## How to run
Open `patchcore_fast.ipynb` in Google Colab or Kaggle and run all cells. It runs on CPU and downloads the dataset if needed.

## Data licence
[MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) is licensed CC BY-NC-SA 4.0 (non-commercial use). The images are not included in this repository.
