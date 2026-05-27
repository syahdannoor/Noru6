"""
NHITS Forecast — Neural Hierarchical Interpolation for Time Series
PyTorch CUDA implementation for XAUUSD M5/M3 prediction.
Predicts 10-20 candles ahead as signal filter for auto_trade.
"""

import os
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
from typing import Optional, Tuple

# ── Device ──────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[NHITS] Device: {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────
# Timeframe presets: switch via NHITS_CONFIG["timeframe"] = "M3"
_TIMEFRAME_PRESETS = {
    "M3": {
        "timeframe": "M3",
        "lookback": 200,           # ~10 hours
        "horizon": 20,             # ~1 hour
        "pool_sizes": [4, 8, 12],
        "n_stacks": 4,
        "mlp_units": [256, 256],
        "min_train_samples": 1000,
        "retrain_interval_hours": 2,
    },
    "M5": {
        "timeframe": "M5",
        "lookback": 96,            # ~8 hours
        "horizon": 12,             # ~1 hour
        "pool_sizes": [2, 4, 8],
        "n_stacks": 4,
        "mlp_units": [512, 256],
        "min_train_samples": 500,
        "retrain_interval_hours": 4,
    },
    "M15": {
        "timeframe": "M15",
        "lookback": 48,            # ~12 hours
        "horizon": 10,             # ~2.5 hours
        "pool_sizes": [2, 4],
        "n_stacks": 3,
        "mlp_units": [256, 128],
        "min_train_samples": 400,
        "retrain_interval_hours": 4,
    },
    "M30": {
        "timeframe": "M30",
        "lookback": 40,            # ~20 hours
        "horizon": 8,              # ~4 hours
        "pool_sizes": [2, 4],
        "n_stacks": 3,
        "mlp_units": [128, 64],
        "min_train_samples": 300,
        "retrain_interval_hours": 6,
    },
    "H1": {
        "timeframe": "H1",
        "lookback": 36,            # 36 hours
        "horizon": 6,              # 6 hours
        "pool_sizes": [2],
        "n_stacks": 2,
        "mlp_units": [128, 64],
        "min_train_samples": 200,
        "retrain_interval_hours": 8,
    },
    "H4": {
        "timeframe": "H4",
        "lookback": 30,            # 5 days
        "horizon": 5,              # 20 hours
        "pool_sizes": [2],
        "n_stacks": 2,
        "mlp_units": [64, 32],
        "min_train_samples": 150,
        "retrain_interval_hours": 12,
    },
    "D1": {
        "timeframe": "D1",
        "lookback": 20,            # 20 days
        "horizon": 3,              # 3 days
        "pool_sizes": [1],
        "n_stacks": 2,
        "mlp_units": [64, 32],
        "min_train_samples": 200,  # need >120 for sequences
        "retrain_interval_hours": 24,
    },
}

NHITS_CONFIG = {
    "enabled": True,
    "timeframe": "M5",                  # Active timeframe: "M5" or "M3"
    # Architecture (defaults — overridden by preset)
    "n_stacks": 4,
    "mlp_units": [512, 256],
    "batch_size": 64,
    "epochs": 50,
    "learning_rate": 0.001,
    "validation_split": 0.15,
    "confidence_threshold": 0.5,
    "model_path": os.path.join(os.path.dirname(__file__), "nhits_model.pth"),
    "stats_path": os.path.join(os.path.dirname(__file__), "nhits_stats.json"),
    # Override with preset values
    **_TIMEFRAME_PRESETS["M5"],
}

# ─────────────────────────────────────────────
# NHITS Stack — single temporal scale (PyTorch)
# ─────────────────────────────────────────────
class NHITSStack(nn.Module):
    """Single NHITS stack with downsampling + MLP + backcast/forecast heads."""

    def __init__(self, input_size: int, horizon: int, pool_size: int,
                 features: int, mlp_units: list):
        super().__init__()
        self.pool_size = pool_size
        self.input_size = input_size
        self.features = features

        pooled_len = max(1, input_size // pool_size)
        flat_dim = pooled_len * features

        # Downsampling
        if pool_size > 1:
            self.pool = nn.AvgPool1d(kernel_size=pool_size, stride=pool_size)
        else:
            self.pool = nn.Identity()

        # MLP — built in _build_mlp
        self._build_mlp(pooled_len, features, mlp_units)

        self.backcast_head = nn.Linear(mlp_units[-1] if mlp_units else flat_dim, input_size * features)
        self.forecast_head = nn.Linear(mlp_units[-1] if mlp_units else flat_dim, horizon)

    def _build_mlp(self, pooled_len, features, mlp_units):
        layers = []
        in_dim = pooled_len * features
        # Flatten
        # First dense
        layers.append(nn.Flatten())
        layers.append(nn.Linear(in_dim, in_dim))
        layers.append(nn.ReLU())
        for u in mlp_units:
            layers.append(nn.Linear(in_dim, u))
            layers.append(nn.ReLU())
            in_dim = u
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        # x: (batch, features, input_size) — PyTorch uses (N, C, L) for pooling
        # We receive (batch, input_size, features) — need to permute
        B, L, F = x.shape
        x_t = x.permute(0, 2, 1)  # (B, F, L)

        # Downsample
        x_pooled = self.pool(x_t)  # (B, F, L//pool)
        x_pooled = x_pooled.permute(0, 2, 1)  # (B, L//pool, F)

        # MLP
        mlp_out = self.mlp(x_pooled)  # (B, mlp_units[-1])

        # Backcast: reconstruct input (residual)
        bc = self.backcast_head(mlp_out)  # (B, input_size * features)
        bc = bc.view(B, L, F)

        # Forecast: predict horizon close prices
        fc = self.forecast_head(mlp_out)  # (B, horizon)
        fc = fc.unsqueeze(-1)  # (B, horizon, 1)

        return bc, fc


# ─────────────────────────────────────────────
# Full NHITS Model (PyTorch)
# ─────────────────────────────────────────────
class NHITSModel(nn.Module):
    """NHITS: multiple stacks with hierarchical downsampling.

    Each stack receives the residual of the previous stack (gradient boosting).
    Forecasts from all stacks are summed for final multi-horizon prediction.
    """

    def __init__(self, input_size: int, horizon: int, n_stacks: int,
                 pool_sizes: list, features: int, mlp_units: list):
        super().__init__()
        self.horizon = horizon
        self.n_stacks = n_stacks

        self.stacks = nn.ModuleList([
            NHITSStack(input_size, horizon, pool_sizes[i] if i < len(pool_sizes) else 2,
                       features, mlp_units)
            for i in range(n_stacks)
        ])

    def forward(self, x):
        # x: (batch, input_size, features)
        total_forecast = 0
        residual = x

        for stack in self.stacks:
            backcast, forecast = stack(residual)
            residual = residual - backcast  # residual connection
            total_forecast = total_forecast + forecast

        return total_forecast  # (batch, horizon, 1)


# ─────────────────────────────────────────────
# NHITS Engine — data, train, predict, signal
# ─────────────────────────────────────────────
class NHITSEngine:
    """End-to-end NHITS forecast engine for XAUUSD."""

    def __init__(self, config: dict = None):
        self.cfg = {**NHITS_CONFIG, **(config or {})}
        self._apply_preset(self.cfg.get("timeframe", "M5"))
        # Apply any user overrides after preset
        if config:
            self.cfg.update(config)
        self.model: Optional[NHITSModel] = None
        self.stats: dict = {}        # normalization stats
        self.last_train_time: float = 0
        self.ready = False
        self.device = DEVICE

    def _apply_preset(self, tf: str):
        """Apply timeframe preset (M5 or M3) to config and file paths."""
        preset = _TIMEFRAME_PRESETS.get(tf.upper())
        if not preset:
            print(f"[NHITS] Unknown timeframe '{tf}', falling back to M5")
            preset = _TIMEFRAME_PRESETS["M5"]
        self.cfg.update(preset)
        # Unique model/stats path per timeframe
        base = os.path.dirname(__file__)
        self.cfg["model_path"] = os.path.join(base, f"nhits_model_{tf.lower()}.pth")
        self.cfg["stats_path"] = os.path.join(base, f"nhits_stats_{tf.lower()}.json")
        print(f"[NHITS] Preset: {tf} | lookback={self.cfg['lookback']} → horizon={self.cfg['horizon']} | "
              f"pool={self.cfg['pool_sizes']} | min_samples={self.cfg['min_train_samples']}")

    # ── Data ──────────────────────────────
    def fetch_data(self, connector) -> pd.DataFrame:
        """Fetch OHLCV data from MT5 connector for the configured timeframe."""
        count = max(self.cfg["min_train_samples"], self.cfg["lookback"] + self.cfg["horizon"] + 20)
        df = connector.get_rates(self.cfg["timeframe"], count=count)
        if df.empty:
            return df

        # Ensure we have enough data
        if len(df) < self.cfg["lookback"] + self.cfg["horizon"] + 10:
            return pd.DataFrame()

        return df

    def prepare_sequences(self, df: pd.DataFrame, fit: bool = False
                          ) -> Tuple[np.ndarray, np.ndarray]:
        """Create (X, y) sequences from OHLCV DataFrame.

        X: (N, lookback, 5)  — OHLCV
        y: (N, horizon)      — future close prices
        """
        lookback = self.cfg["lookback"]
        horizon = self.cfg["horizon"]

        # Features: open, high, low, close, volume
        features = ["open", "high", "low", "close", "tick_volume"]
        data = df[features].values.astype(np.float32)

        if fit:
            # Compute & store normalization stats
            self.stats = {
                "mean": data.mean(axis=0).tolist(),
                "std": data.std(axis=0).tolist(),
            }
            # Save to file
            try:
                with open(self.cfg["stats_path"], "w") as f:
                    json.dump(self.stats, f, indent=2)
            except Exception:
                pass

        # Normalize
        mean = np.array(self.stats.get("mean", [0, 0, 0, 0, 0]))
        std = np.array(self.stats.get("std", [1, 1, 1, 1, 1]))
        std = np.where(std < 1e-8, 1.0, std)
        data_norm = (data - mean) / std

        # Create sequences
        X, y = [], []
        for i in range(len(data_norm) - lookback - horizon):
            X.append(data_norm[i:i + lookback])
            y.append(data_norm[i + lookback:i + lookback + horizon, 3])  # close price

        if len(X) == 0:
            return np.array([]), np.array([])

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    # ── Model ──────────────────────────────
    def _build_model(self):
        """Build fresh NHITS model."""
        features = 5  # OHLCV
        self.model = NHITSModel(
            input_size=self.cfg["lookback"],
            horizon=self.cfg["horizon"],
            n_stacks=self.cfg["n_stacks"],
            pool_sizes=self.cfg["pool_sizes"],
            features=features,
            mlp_units=self.cfg["mlp_units"],
        ).to(self.device)

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.cfg["learning_rate"])
        self.loss_fn = nn.MSELoss()

    def save_weights(self):
        """Save model weights."""
        if self.model:
            try:
                torch.save(self.model.state_dict(), self.cfg["model_path"])
                print(f"[NHITS] Weights saved to {self.cfg['model_path']}")
            except Exception as e:
                print(f"[NHITS] Save weights error: {e}")

    def load_weights(self) -> bool:
        """Load saved weights. Returns True if successful."""
        if not os.path.exists(self.cfg["model_path"]):
            return False
        if not self.model:
            self._build_model()
        try:
            # Build model with dummy input
            dummy = torch.zeros((1, self.cfg["lookback"], 5), dtype=torch.float32, device=self.device)
            self.model(dummy)
            state_dict = torch.load(self.cfg["model_path"], map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            return True
        except Exception as e:
            print(f"[NHITS] Load weights error: {e}")
            return False

    # ── Training ───────────────────────────
    def train(self, connector, force: bool = False) -> bool:
        """Train NHITS on live MT5 data.

        Returns True if training completed and model is ready.
        """
        now = time.time()
        interval = self.cfg["retrain_interval_hours"] * 3600

        # Skip if recently trained (unless forced)
        if not force and self.ready and (now - self.last_train_time) < interval:
            return True

        # Fetch data
        df = self.fetch_data(connector)
        if df.empty:
            print("[NHITS] No data to train on")
            return self.ready

        print(f"[NHITS] Training on {len(df)} candles ({self.cfg['timeframe']})...")

        # Prepare sequences (fit = compute stats)
        X_np, y_np = self.prepare_sequences(df, fit=True)
        if len(X_np) < 100:
            print(f"[NHITS] Too few samples ({len(X_np)}), skipping training")
            return self.ready

        # Convert to tensors
        X_t = torch.from_numpy(X_np).to(self.device)
        y_t = torch.from_numpy(y_np).to(self.device)

        # Build or reset model
        self._build_model()

        # Training loop
        n_samples = len(X_t)
        val_split = self.cfg["validation_split"]
        n_val = max(1, int(n_samples * val_split))
        n_train = n_samples - n_val

        # Shuffle and split
        idx = torch.randperm(n_samples)
        train_idx = idx[:n_train]
        val_idx = idx[n_train:]

        X_train, y_train = X_t[train_idx], y_t[train_idx]
        X_val, y_val = X_t[val_idx], y_t[val_idx]

        batch_size = self.cfg["batch_size"]
        epochs = self.cfg["epochs"]

        best_val_loss = float('inf')
        best_state = None
        patience = 5
        patience_counter = 0
        val_mae = float('inf')

        t0 = time.time()
        self.model.train()

        for epoch in range(epochs):
            # Train
            epoch_loss = 0.0
            n_batches = 0
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train[i:i + batch_size]
                batch_y = y_train[i:i + batch_size]

                self.optimizer.zero_grad()
                pred = self.model(batch_X)  # (B, H, 1)
                pred = pred.squeeze(-1)     # (B, H)
                loss = self.loss_fn(pred, batch_y)
                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            # Validate
            self.model.eval()
            with torch.no_grad():
                val_pred = self.model(X_val).squeeze(-1)
                val_loss = self.loss_fn(val_pred, y_val).item()
                val_mae = torch.abs(val_pred - y_val).mean().item()
            self.model.train()

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    break

        # Restore best weights
        if best_state:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        elapsed = time.time() - t0

        self._last_val = {"val_loss": round(best_val_loss, 5), "val_mae": round(val_mae, 5)}

        print(f"[NHITS] ✅ Trained in {elapsed:.1f}s | val_loss={best_val_loss:.5f} | val_mae={val_mae:.5f} | device={self.device}")

        # Save
        self.save_weights()
        self.last_train_time = now
        self.ready = True

        return True

    # ── Inference ──────────────────────────
    def predict(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """Generate forecast for the latest window.

        Returns array of shape (horizon,) with predicted close prices (original scale).
        Returns None if not ready or insufficient data.
        """
        if not self.ready or self.model is None:
            # Try loading saved model
            if not self._try_load_saved():
                return None

        lookback = self.cfg["lookback"]
        if len(df) < lookback:
            return None

        # Get latest window
        features = ["open", "high", "low", "close", "tick_volume"]
        data = df[features].values[-lookback:].astype(np.float32)

        # Normalize
        if not self.stats:
            self._try_load_stats()
        mean = np.array(self.stats.get("mean", [0, 0, 0, 0, 0]))
        std = np.array(self.stats.get("std", [1, 1, 1, 1, 1]))
        std = np.where(std < 1e-8, 1.0, std)
        data_norm = (data - mean) / std

        # Predict
        X = torch.from_numpy(data_norm.astype(np.float32)).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            pred_norm = self.model(X)[0]  # (horizon, 1)
        pred_norm = pred_norm[:, 0].cpu().numpy()  # (horizon,)

        # Denormalize
        close_mean = mean[3]
        close_std = std[3]
        pred = pred_norm * close_std + close_mean

        return pred

    def _try_load_saved(self) -> bool:
        """Load saved model + stats from disk."""
        if not os.path.exists(self.cfg["model_path"]):
            return False
        self._try_load_stats()
        self._build_model()
        if self.load_weights():
            self.ready = True
            self.last_train_time = os.path.getmtime(self.cfg["model_path"])
            print(f"[NHITS] Loaded saved model from {self.cfg['model_path']} (device={self.device})")
            return True
        return False

    def _try_load_stats(self):
        if os.path.exists(self.cfg["stats_path"]):
            try:
                with open(self.cfg["stats_path"]) as f:
                    self.stats = json.load(f)
            except Exception:
                pass

    # ── Signal ─────────────────────────────
    def get_signal(self, df: pd.DataFrame, current_price: float) -> dict:
        """Generate trading signal from NHITS forecast.

        Returns dict with:
          signal: "BUY" | "SELL" | "NONE_FORECAST"
          confidence: 0.0-1.0
          forecast_prices: list of predicted closes
          reason: str
        """
        forecast = self.predict(df)
        if forecast is None:
            return {
                "signal": "NONE_FORECAST",
                "confidence": 0,
                "forecast_prices": [],
                "reason": "NHITS model not ready",
            }

        horizon = self.cfg["horizon"]
        forecast_end = forecast[-1]
        forecast_start = forecast[0]

        # Compute predicted change
        price_change = forecast_end - forecast_start
        pct_change = price_change / current_price * 100

        # Direction based on forecast
        threshold = 0.05  # 0.05% minimum move
        signal = "NONE_FORECAST"
        confidence = 0.0

        if pct_change > threshold:
            # Forecast bullish
            conf = min(abs(pct_change) / 0.3, 0.95)
            if conf >= self.cfg["confidence_threshold"]:
                signal = "BUY"
                confidence = round(conf, 2)
        elif pct_change < -threshold:
            conf = min(abs(pct_change) / 0.3, 0.95)
            if conf >= self.cfg["confidence_threshold"]:
                signal = "SELL"
                confidence = round(conf, 2)

        # Details
        forecast_prices = [round(float(f), 2) for f in forecast]
        reason_parts = [
            f"NHITS {self.cfg['timeframe']}",
            f"forecast {horizon}c → ${forecast_end:.2f}",
            f"Δ={pct_change:+.2f}%",
        ]
        if signal != "NONE_FORECAST":
            reason_parts.append(f"conf={confidence:.0%}")

        return {
            "signal": signal,
            "confidence": confidence,
            "forecast_prices": forecast_prices,
            "reason": " | ".join(reason_parts),
        }

    def predict_signal(self, connector, current_price: float) -> dict:
        """Get NHITS signal directly from MT5 connector (one-shot)."""
        df = connector.get_rates(self.cfg["timeframe"],
                                  count=self.cfg["lookback"] + 20)
        if df.empty:
            return {"signal": "NONE_FORECAST", "confidence": 0,
                    "forecast_prices": [], "reason": "No data"}
        return self.get_signal(df, current_price)

    def needs_retrain(self) -> bool:
        """Check if model needs retraining based on time interval."""
        if not self.ready:
            return True
        interval = self.cfg["retrain_interval_hours"] * 3600
        return (time.time() - self.last_train_time) > interval


# ─────────────────────────────────────────────
# Singleton for integration with auto_trade
# ─────────────────────────────────────────────
_engine = None

def get_engine(config: dict = None) -> NHITSEngine:
    global _engine
    if _engine is None:
        _engine = NHITSEngine(config)
    return _engine


if __name__ == "__main__":
    print("=" * 50)
    print("  NHITS Forecast — Quick Test (PyTorch)")
    print("=" * 50)

    # Quick test: build model and verify shapes
    engine = NHITSEngine()
    engine._build_model()
    dummy = torch.randn(2, 96, 5).to(DEVICE)
    with torch.no_grad():
        pred = engine.model(dummy)
    print(f"Device:     {engine.device}")
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {pred.shape}  (expected: 2, 12, 1)")
    n_params = sum(p.numel() for p in engine.model.parameters())
    print(f"Model params: {n_params:,}")
    print("✅ NHITS PyTorch model built successfully")
