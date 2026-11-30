# Sports Ball Image Classification

An exploratory computer vision and machine learning project developed at Université Paris-Saclay by Arnaud Nguyen and Raphaël Rabuteau.

## Objective
Distinguish basketballs from footballs using a small dataset of 20 images (10 per class) and handcrafted image features.

## Approach
- Background filtering using estimated corner colors, grayscale conversion and thresholding.
- Center and radius estimation, including a manual center correction for one image.
- Handcrafted features based on pixel intensities and color diversity.
- Feature standardization and exploratory visualization.
- K-nearest neighbors, perceptron and radius-neighbor (Parzen-window) experiments with repeated stratified 50/50 splits.

## Reported results
Values transcribed from the original analysis, not independently reproduced.

| Model | Mean validation error | Mean accuracy |
|---|---:|---:|
| Perceptron | 52% | 48% |
| Parzen window | 50% | 50% |
| KNN (1) | 46% | 54% |
| KNN (2) | 42% | 58% |
| KNN (3) | 41% | 59% |

## Files
- `0_analyse.md`: main analysis in Jupytext MyST format.
- `2_premiere_analyse_ACP.md`, `3_extraction_d_attributs.md`: original guided exploratory worksheets, including instructor-provided material.
- `utilities.py`: original shared course utilities and project-specific functions.
- `data/`: source images (private draft only until redistribution rights are confirmed).
- `crop_data.csv`: intermediate pixel data (same redistribution caveat).

## Environment
The original project used Jupyter and the university-specific `intro_science_donnees` module. Install the standard dependencies with `pip install -r requirements.txt`, obtain the course module through authorized university resources, then open the MyST notebooks using Jupytext (or convert with `jupytext --to ipynb 0_analyse.md`). Execute from the repository root. This is an archival snapshot, not a fully reproducible standalone package. Some original cells contain undefined references or incomplete implementations; the full analysis has not been rerun.

## Limitations
The sample is very small and visually heterogeneous. Standardization before splitting may leak information across train/test sets; repeated splits are not independent. Results should not be interpreted as generalizable performance. CNN, YOLO and ResNet were course topics, not implemented models in this project.

## Authors and credits
- Arnaud Nguyen
- Raphaël Rabuteau

Course scaffolding and supplied utilities are not claimed as original student work. No open-source license is asserted for third-party materials. Confirm permission from the university, coauthor and image rights holders before public distribution, including the derived pixel CSV. Keep this archive private until those checks are complete.
