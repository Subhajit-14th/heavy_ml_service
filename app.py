import os
import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, jsonify, request
from flask_cors import CORS
from sklearn.preprocessing import StandardScaler

from ml_engine.models.gru_attention_model import train_and_predict_gru_attn
from ml_engine.models.tcn_model import train_and_predict_tcn
from ml_engine.models.lstm_model import train_and_predict_lstm
from ml_engine.models.chronos_model import predict_chronos_zero_shot, _get_pipeline

app = Flask(__name__)
CORS(app)


def to_series(col: pd.DataFrame | pd.Series) -> pd.Series:
    """Ensures a pandas column selection is always a 1D float Series."""
    if isinstance(col, pd.DataFrame):
        return pd.Series(col.to_numpy()[:, 0], index=col.index, dtype=float)
    return pd.Series(col.to_numpy(), index=col.index, dtype=float)


def prepare_features(df: pd.DataFrame):
    """Builds basic technical features and returns (X_train, y_train, X_latest) as DataFrame/Series."""
    data = df.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    close = to_series(data["Close"])
    volume = to_series(data["Volume"])

    feat = pd.DataFrame(index=data.index)
    feat["return_1d"] = close.pct_change(1)
    feat["return_5d"] = close.pct_change(5)
    feat["sma_5_ratio"] = close / close.rolling(5).mean() - 1
    feat["sma_10_ratio"] = close / close.rolling(10).mean() - 1
    feat["sma_20_ratio"] = close / close.rolling(20).mean() - 1
    feat["volatility_10"] = feat["return_1d"].rolling(10).std()
    feat["volume_change"] = volume.pct_change(1).replace([np.inf, -np.inf], np.nan)

    # Next-day direction target: 1 if tomorrow's close > today's close, else 0
    feat["target"] = (close.shift(-1) > close).astype(float)

    # Latest row for inference (does not need target)
    latest_feats = feat.drop(columns=["target"]).dropna()
    train_feats = feat.dropna()

    feature_cols = [c for c in train_feats.columns if c != "target"]

    scaler = StandardScaler()
    X_train = pd.DataFrame(
        scaler.fit_transform(train_feats[feature_cols].values),
        columns=feature_cols,
        index=train_feats.index,
    )
    y_train = pd.Series(train_feats["target"].values, index=train_feats.index)
    X_latest = pd.DataFrame(
        scaler.transform(latest_feats[feature_cols].values),
        columns=feature_cols,
        index=latest_feats.index,
    )

    return X_train, y_train, X_latest


@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "heavy-ai-ml-service"})


@app.route("/predict-heavy", methods=["GET"])
def predict_heavy():
    symbol = request.args.get("symbol", "TCS.NS").strip().upper()
    use_chronos = request.args.get("use_chronos", "true").lower() == "true"

    if not symbol.endswith(".NS") and not symbol.endswith(".BO"):
        symbol = f"{symbol}.NS"

    try:
        df = yf.download(symbol, period="2y", interval="1d", progress=False)
        if df is None or df.empty:
            return jsonify({"status": "error", "message": f"No data for {symbol}"}), 404

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        X_train, y_train, X_latest = prepare_features(df)
        close_series = to_series(df["Close"])

        results = {}

        try:
            results["gru_attention"] = train_and_predict_gru_attn(X_train, y_train, X_latest)
        except Exception as e:
            results["gru_attention"] = {"error": str(e)}

        try:
            results["tcn"] = train_and_predict_tcn(X_train, y_train, X_latest)
        except Exception as e:
            results["tcn"] = {"error": str(e)}

        try:
            results["lstm"] = train_and_predict_lstm(X_train, y_train, X_latest)
        except Exception as e:
            results["lstm"] = {"error": str(e)}

        if use_chronos:
            try:
                results["chronos"] = predict_chronos_zero_shot(close_series)
            except Exception as e:
                results["chronos"] = {"error": str(e)}

        return jsonify({
            "status": "success",
            "symbol": symbol,
            "data": results,
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    print("[INFO] Preloading Chronos pipeline...")
    try:
        _get_pipeline()
        print("[INFO] Chronos ready!")
    except Exception as e:
        print(f"[WARN] Chronos preload failed: {e}")

    port = int(os.environ.get("PORT", 5003))
    app.run(host="0.0.0.0", port=port, debug=False)