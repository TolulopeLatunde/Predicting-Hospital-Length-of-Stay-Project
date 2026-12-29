import numpy as np
from evaluate import synthetic, evaluate

def test_benchmark():
    frame = synthetic(200)
    frame.loc[0, "glucose"] = np.nan
    report, results = evaluate(frame)
    assert report["test_rows"] == 40
    assert len(results) == 40
    assert np.isfinite(results.to_numpy()).all()
    assert np.allclose(results.actual-results.predicted, results.residual)
    assert report["selected_model"] in report["cv_mae"]
    assert evaluate(frame)[0] == report
