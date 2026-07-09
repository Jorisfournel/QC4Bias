import pandas as pd
from qc4bias.QC.GenerateQCDataset.metrics import recompute_metrics, compute_metrics_2d


def recompute_metrics(
    dataframe: pd.DataFrame,
    n_classes: int = 3,
) -> pd.DataFrame:
    """
    Recompute 2D metrics from saved prediction and GT PNG paths in a dataframe.

    Parameters
    ----------
    dataframe : pd.DataFrame
        DataFrame with 'pred_path' and 'gt_path' columns.
    n_classes : int

    Returns
    -------
    pd.DataFrame with 2D metric columns added/updated.
    """
    rows = []
    for _, row in dataframe.iterrows():
        pred = cv2.imread(row['pred_path'], cv2.IMREAD_GRAYSCALE)
        gt   = cv2.imread(row['gt_path'],   cv2.IMREAD_GRAYSCALE)
        if pred is None or gt is None:
            rows.append(row.to_dict())
            continue
        pred = np.clip(pred, 0, n_classes - 1).astype(np.uint8)
        gt   = np.clip(gt,   0, n_classes - 1).astype(np.uint8)
        metrics = compute_metrics_2d(pred, gt, n_classes)
        r = row.to_dict()
        r.update(metrics)
        rows.append(r)
    return pd.DataFrame(rows)
