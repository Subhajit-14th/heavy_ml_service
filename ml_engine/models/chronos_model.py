import numpy as np
import pandas as pd
import torch

_CHRONOS_PIPELINE = None


def _get_pipeline():
    """Singleton loader — ekbar-i model RAM/VRAM-e load kore."""
    global _CHRONOS_PIPELINE
    if _CHRONOS_PIPELINE is not None:
        return _CHRONOS_PIPELINE

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        from chronos import Chronos2Pipeline

        _CHRONOS_PIPELINE = Chronos2Pipeline.from_pretrained(
            "amazon/chronos-2",
            device_map=device,
        )
        return _CHRONOS_PIPELINE
    except Exception:
        # Fallback: Chronos-Bolt (kom RAM ar fast CPU inference)
        from chronos import BaseChronosPipeline

        _CHRONOS_PIPELINE = BaseChronosPipeline.from_pretrained(
            "amazon/chronos-bolt-tiny",
            device_map=device,
        )
        return _CHRONOS_PIPELINE


def predict_chronos_zero_shot(close_series: pd.Series, context_len: int = 128) -> dict:
    """
    Zero-shot foundation model diye next-day UP probability ar quantile range return kore.
    """
    raw_values = np.asarray(close_series.dropna().to_numpy(dtype=np.float64, na_value=np.nan))
    values = raw_values[np.isfinite(raw_values)][-context_len:]

    if values.size < 30:
        return {"up_prob": 0.5, "q10": None, "q50": None, "q90": None}

    last_close = float(values[-1])

    try:
        pipeline = _get_pipeline()

        # Chronos-2 / 3 predict_df interface
        if hasattr(pipeline, "predict_df"):
            timestamps = pd.date_range(end=pd.Timestamp.today(), periods=len(values), freq="B")
            context_df = pd.DataFrame({
                "id": ["stock"] * len(values),
                "timestamp": timestamps,
                "target": values,
            })
            forecast_df = pipeline.predict_df(
                context_df,
                prediction_length=1,
                quantile_levels=[0.1, 0.5, 0.9],
                id_column="id",
                timestamp_column="timestamp",
                target="target",
            )
            q10 = float(forecast_df["0.1"].iloc[0])
            q50 = float(forecast_df["0.5"].iloc[0])
            q90 = float(forecast_df["0.9"].iloc[0])
        else:
            # Chronos-Bolt / generic tensor interface
            ctx = torch.tensor(values, dtype=torch.float32).unsqueeze(0)
            quantiles, _ = pipeline.predict_quantiles(
                inputs=ctx,
                prediction_length=1,
                quantile_levels=[0.1, 0.5, 0.9],
            )
            q_tensor = quantiles[0] if isinstance(quantiles, list) else quantiles
            q_arr = q_tensor.detach().cpu().numpy().reshape(-1, 3)
            q10, q50, q90 = float(q_arr[0, 0]), float(q_arr[0, 1]), float(q_arr[0, 2])

        # Median price return & spread theke smooth UP probability
        expected_ret = (q50 - last_close) / last_close
        spread = max((q90 - q10) / last_close, 1e-4)
        z_score = np.clip(expected_ret / (0.5 * spread), -3.0, 3.0)
        up_prob = float(1.0 / (1.0 + np.exp(-z_score)))

        return {
            "up_prob": up_prob,
            "q10": round(q10, 2),
            "q50": round(q50, 2),
            "q90": round(q90, 2),
        }
    except Exception:
        return {"up_prob": 0.5, "q10": None, "q50": None, "q90": None}