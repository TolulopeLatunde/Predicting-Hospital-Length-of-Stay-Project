# Hospital length-of-stay prediction

## Decision problem
Estimate admission duration to explore potential applications in hospital capacity planning. This is a portfolio study, not a clinical decision tool.

## Reproducible benchmark

```sh
python -m pip install -r requirements.txt
python evaluate.py
python -m pytest -q
```

The default benchmark uses 600 deterministic synthetic rows with artificial feature values and a deliberately constructed target. It requires no database or credentials. For an appropriately licensed dataset with the expected columns, use `python evaluate.py --csv /path/to/LengthOfStay.csv --output real-evaluation`. Do not commit sensitive data or predictions.

## Evaluation design

- Median baseline and random forest regression.
- Train/holdout split with five-fold cross-validation on training data only for model selection.
- Imputation and categorical encoding fitted within each training fold.
- Holdout MAE and RMSE in target units, R-squared, and baseline MAE.
- Exported actual, predicted and residual values for downstream BI analysis.

The synthetic benchmark demonstrates mechanics, not real-world accuracy. Real-data use requires verifying feature availability at prediction time, patient grouping, temporal validation, subgroup performance and data licensing. No clinical deployment or realised savings are claimed.

## Original exploratory work

`Lenght of Stay.ipynb` contains the original experiments with Random Forest, Decision Tree, XGBoost, stacking and clustering. Its source dataset is described at https://microsoft.github.io/r-server-hospital-length-of-stay/input_data.html. The notebook is retained for historical context; it contains environment-specific paths and inconsistent inference preprocessing and is not the recommended execution path.

## Related work

- [Hospital data warehouse](https://github.com/TolulopeLatunde/Scalable-Data-Engineering-of-Hospital-Length-of-Stay)
- [Tableau visualisation](https://github.com/TolulopeLatunde/Hospital-Length-of-Stay-Visualisation-Tableau)

The new benchmark exports a BI-ready CSV; automated integration with the other repositories is not yet established.
