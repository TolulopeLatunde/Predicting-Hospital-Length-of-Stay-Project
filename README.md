# Hospital length-of-stay prediction

I wanted to see whether a regression model could estimate hospital stays more accurately than a simple median baseline. I used a synthetic benchmark to show how to compare the models for a capacity-planning question.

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

The benchmark uses synthetic records. To evaluate performance on real admissions, check data licensing, group records by patient where appropriate, validate across time and subgroups, and use only features available at the point of prediction.

## Original exploratory work

`Lenght of Stay.ipynb` contains the original experiments with Random Forest, Decision Tree, XGBoost, stacking and clustering. Its source dataset is described at https://microsoft.github.io/r-server-hospital-length-of-stay/input_data.html. The notebook records my early experiments. Use the benchmark above to reproduce the evaluation, as the original notebook has local paths and inconsistent inference preprocessing.

## Related work

- [Hospital data warehouse](https://github.com/TolulopeLatunde/Scalable-Data-Engineering-of-Hospital-Length-of-Stay)
- [Tableau visualisation](https://github.com/TolulopeLatunde/Hospital-Length-of-Stay-Visualisation-Tableau)

Use the benchmark's CSV manually with the related Tableau analysis.
