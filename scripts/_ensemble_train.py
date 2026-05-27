"""
NHITS Ensemble Engine v1
4 models per TF → averaged forecast → trading signal
Ensemble_0: current (seed 42)
Ensemble_1: tuned (seed 99, larger mlp)
Ensemble_2: tuned (seed 123, wider pools)
Ensemble_3: tuned (seed 456, deeper stacks)
"""

import os, sys, time, json, shutil
import numpy as np
import pandas as pd
import torch
import MetaTrader5 as mt5
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nhits_forecast import NHITSEngine, _TIMEFRAME_PRESETS, DEVICE

SYMBOL = "XAUUSD"
TIMEFRAMES = ["M3", "M5", "M15", "M30", "H1", "H4", "D1"]
ENSEMBLE_DIR = os.path.join(os.path.dirname(__file__), "..", "ensemble")

TF_MT5 = {
    "M3": mt5.TIMEFRAME_M3, "M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30, "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}

# ── 4 Ensemble Variants ──
ENSEMBLE_VARIANTS = [
    {
        "name": "ensemble_0",
        "seed": 42,
        "desc": "Baseline (current params)",
        "mod": {},  # no changes
    },
    {
        "name": "ensemble_1",
        "seed": 99,
        "desc": "Larger MLP + more epochs",
        "mod": {"mlp_units_mult": 1.5, "max_epochs": 80, "learning_rate": 5e-4},
    },
    {
        "name": "ensemble_2",
        "seed": 123,
        "desc": "Wider pools + more stacks",
        "mod": {"pool_expand": True, "n_stacks_add": 1, "learning_rate": 2e-3},
    },
    {
        "name": "ensemble_3",
        "seed": 456,
        "desc": "Deeper stacks + dropout",
        "mod": {"n_stacks_add": 2, "mlp_units_mult": 0.8, "batch_size": 48},
    },
]


class ConnectorWrapper:
    def __init__(self, tf_name):
        self.tf_name = tf_name
    def get_rates(self, *args, **kwargs):
        count = kwargs.get('count', 500)
        rates = mt5.copy_rates_from_pos(SYMBOL, TF_MT5[self.tf_name], 0, count)
        if rates is None: return pd.DataFrame()
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        return df
    def symbol_info_tick(self, symbol):
        return mt5.symbol_info_tick(symbol)
    def get_account_info(self):
        acc = mt5.account_info()
        return {"balance": acc.balance, "equity": acc.equity} if acc else {}


def build_variant_cfg(tf_name, preset, variant):
    """Build NHITS config for a specific variant."""
    mlp = list(preset["mlp_units"])
    mult = variant.get("mod", {}).get("mlp_units_mult", 1.0)
    if mult != 1.0:
        mlp = [max(32, int(u * mult)) for u in mlp]

    pools = list(preset["pool_sizes"])
    if variant.get("mod", {}).get("pool_expand"):
        pools = [max(1, p * 2) if p > 1 else p for p in pools]

    n_stacks = preset["n_stacks"] + variant.get("mod", {}).get("n_stacks_add", 0)

    cfg = {
        "timeframe": tf_name,
        "lookback": preset["lookback"],
        "horizon": preset["horizon"],
        "pool_sizes": pools,
        "n_stacks": n_stacks,
        "mlp_units": mlp,
        "min_train_samples": preset["min_train_samples"],
        "retrain_interval_hours": preset["retrain_interval_hours"],
        "batch_size": variant.get("mod", {}).get("batch_size", 32),
        "learning_rate": variant.get("mod", {}).get("learning_rate", 1e-3),
        "max_epochs": variant.get("mod", {}).get("max_epochs", 50),
        "early_stop_patience": 5,
        "val_split": 0.1,
    }
    return cfg


def train_ensemble():
    """Train all 4 ensemble variants for all 7 TFs."""
    if not mt5.initialize():
        print("[FATAL] MT5 connection failed")
        return

    results = {}
    for tf_name in TIMEFRAMES:
        print(f"\n{'=' * 70}")
        print(f"  {tf_name} — Training 4 Ensemble Models")
        print(f"{'=' * 70}")
        preset = _TIMEFRAME_PRESETS[tf_name]
        connector = ConnectorWrapper(tf_name)
        tf_results = []

        for var in ENSEMBLE_VARIANTS:
            name = var["name"]
            seed = var["seed"]
            desc = var["desc"]
            cfg = build_variant_cfg(tf_name, preset, var)

            print(f"\n  [{name}] seed={seed} | {desc}")
            print(f"    arch: stacks={cfg['n_stacks']} mlp={cfg['mlp_units']} pool={cfg['pool_sizes']}")
            print(f"    train: lr={cfg['learning_rate']} bs={cfg['batch_size']} epochs={cfg['max_epochs']}")

            # Set seed
            torch.manual_seed(seed)
            np.random.seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)

            engine = NHITSEngine(cfg)
            t0 = time.time()
            ok = engine.train(connector, force=True)
            elapsed = time.time() - t0

            if ok and engine.ready:
                tick = mt5.symbol_info_tick(SYMBOL)
                price = tick.bid if tick else 0
                sig = engine.predict_signal(connector, price)

                # Save model weights to ensemble dir
                model_dst = os.path.join(ENSEMBLE_DIR, f"{name}_{tf_name.lower()}.pth")
                stats_dst = os.path.join(ENSEMBLE_DIR, f"{name}_{tf_name.lower()}.json")
                if os.path.exists(engine.cfg["model_path"]):
                    shutil.copy(engine.cfg["model_path"], model_dst)
                if os.path.exists(engine.cfg["stats_path"]):
                    shutil.copy(engine.cfg["stats_path"], stats_dst)

                forecast = [round(float(f), 2) for f in sig.get("forecast_prices", [])]
                result = {
                    "variant": name,
                    "seed": seed,
                    "train_time": round(elapsed, 2),
                    "signal": "NEUTRAL" if sig["signal"] == "NONE_FORECAST" else sig["signal"],
                    "confidence": round(sig.get("confidence", 0), 2),
                    "forecast_prices": forecast,
                    "val_loss": round(engine._last_val.get("val_loss", 0), 5) if hasattr(engine, '_last_val') else 0,
                    "val_mae": round(engine._last_val.get("val_mae", 0), 5) if hasattr(engine, '_last_val') else 0,
                }
                chg = round((forecast[-1] - forecast[0]) / forecast[0] * 100, 2) if len(forecast) > 1 else 0
                print(f"    ✅ {elapsed:.1f}s | {result['signal']:7s} conf={result['confidence']:.2f} | Δ={chg:+.2f}% | →${forecast[-1]:.2f}")
                tf_results.append(result)
            else:
                print(f"    ❌ failed ({elapsed:.1f}s)")
                tf_results.append({
                    "variant": name, "seed": seed, "train_time": round(elapsed, 2),
                    "signal": "ERROR", "confidence": 0, "forecast_prices": [], 
                    "val_loss": 0, "val_mae": 0,
                })

            # Clear GPU cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        results[tf_name] = tf_results

    mt5.shutdown()
    return results


def compute_ensemble(results):
    """Average forecasts across 4 variants, compute ensemble signal."""
    print(f"\n{'=' * 70}")
    print(f"  ENSEMBLE RESULTS — AVERAGED FORECASTS")
    print(f"{'=' * 70}")

    ensemble = {}
    for tf_name in TIMEFRAMES:
        tf_results = results.get(tf_name, [])

        # Collect forecasts from successful models
        all_forecasts = [r["forecast_prices"] for r in tf_results if r["forecast_prices"] and r["signal"] != "ERROR"]
        if not all_forecasts:
            print(f"\n  {tf_name}: ❌ No valid forecasts")
            continue

        # Ensure same length (truncate to shortest)
        min_len = min(len(f) for f in all_forecasts)
        truncated = [f[:min_len] for f in all_forecasts]

        # Average
        avg_forecast = [round(float(np.mean([f[i] for f in truncated])), 2) for i in range(min_len)]

        # Compute ensemble signal
        change_pct = (avg_forecast[-1] - avg_forecast[0]) / avg_forecast[0] * 100
        threshold = 0.05

        if change_pct > threshold:
            conf = min(abs(change_pct) / 0.3, 0.95)
            signal = "BUY" if conf >= 0.5 else "NEUTRAL"
        elif change_pct < -threshold:
            conf = min(abs(change_pct) / 0.3, 0.95)
            signal = "SELL" if conf >= 0.5 else "NEUTRAL"
        else:
            signal = "NEUTRAL"
            conf = 0

        # Confidence = how many models agree on direction
        directions = []
        for f in all_forecasts:
            d = "BUY" if f[-1] > f[0] else "SELL" if f[-1] < f[0] else "NEUTRAL"
            directions.append(d)

        buy_votes = directions.count("BUY")
        sell_votes = directions.count("SELL")
        neutral_votes = directions.count("NEUTRAL")
        agreement = max(buy_votes, sell_votes, neutral_votes) / len(directions) * 100

        ensemble[tf_name] = {
            "signal": signal,
            "confidence": round(conf, 2),
            "avg_forecast": avg_forecast,
            "change_pct": round(change_pct, 2),
            "n_models": len(all_forecasts),
            "buy_votes": buy_votes,
            "sell_votes": sell_votes,
            "neutral_votes": neutral_votes,
            "agreement_pct": round(agreement, 0),
            "individual_signals": [r["signal"] for r in tf_results],
            "individual_forecasts": [r["forecast_prices"] for r in tf_results],
        }

        print(f"\n  {tf_name}")
        print(f"    Ensemble forecast: {avg_forecast}")
        print(f"    Δ={change_pct:+.2f}% → ${avg_forecast[-1]:.2f}")
        print(f"    Signal: {signal} (conf={conf:.2f})")
        print(f"    Agreement: {agreement:.0f}% ({buy_votes}B/{sell_votes}S/{neutral_votes}N)")
        print(f"    Models: {' | '.join(r['signal'] for r in tf_results)}")

    # Weighted consensus across all TFs
    print(f"\n{'=' * 70}")
    print(f"  FINAL ENSEMBLE CONSENSUS — ALL TIMEFRAMES")
    print(f"{'=' * 70}")

    weights = {"M3": 0.6, "M5": 0.8, "M15": 1.0, "M30": 1.2, "H1": 1.5, "H4": 2.0, "D1": 3.0}
    w_buy = w_sell = 0.0

    print(f"\n  {'TF':6s} | {'Ens Sig':8s} | {'Δ%':8s} | {'Conf':5s} | {'Agree':5s} | {'Weight':7s}")
    print(f"  {'-'*6} | {'-'*8} | {'-'*8} | {'-'*5} | {'-'*5} | {'-'*7}")
    for tf_name in TIMEFRAMES:
        e = ensemble.get(tf_name, {})
        sig = e.get("signal", "N/A")
        chg = f"{e.get('change_pct', 0):+.2f}%"
        conf = f"{e.get('confidence', 0):.2f}"
        agr = f"{e.get('agreement_pct', 0):.0f}%"
        w = weights.get(tf_name, 1.0)

        if sig == "BUY":
            w_buy += w * e.get("confidence", 0.5) * 2
        elif sig == "SELL":
            w_sell += w * e.get("confidence", 0.5) * 2

        print(f"  {tf_name:6s} | {sig:8s} | {chg:8s} | {conf:5s} | {agr:5s} | {w:>5.1f}x")

    total = w_buy + w_sell if w_buy + w_sell > 0 else 1
    buy_pct = w_buy / total * 100
    sell_pct = w_sell / total * 100

    print(f"\n  📊 ENSEMBLE WEIGHTED: BUY = {buy_pct:.1f}% | SELL = {sell_pct:.1f}%")
    if buy_pct > sell_pct + 15:
        print(f"  🧠 FINAL: 🟢🟢 BULLISH ({buy_pct:.0f}%)")
    elif buy_pct > sell_pct + 5:
        print(f"  🧠 FINAL: 🟢 BULLISH-LEAN ({buy_pct:.0f}%)")
    elif sell_pct > buy_pct + 15:
        print(f"  🧠 FINAL: 🔴🔴 BEARISH ({sell_pct:.0f}%)")
    elif sell_pct > buy_pct + 5:
        print(f"  🧠 FINAL: 🔴 BEARISH-LEAN ({sell_pct:.0f}%)")
    else:
        print(f"  🧠 FINAL: ⚪ NEUTRAL")

    # Save ensemble config for auto_trade
    ensemble_data = {
        "generated_at": datetime.now().isoformat(),
        "price": mt5.symbol_info_tick(SYMBOL).bid if mt5.initialize() else 0,
        "ensemble": ensemble,
        "final_bias": "BULLISH" if buy_pct > sell_pct else "BEARISH" if sell_pct > buy_pct else "NEUTRAL",
        "buy_weight": round(buy_pct, 1),
        "sell_weight": round(sell_pct, 1),
    }
    save_path = os.path.join(ENSEMBLE_DIR, "ensemble_results.json")
    tmp_path = save_path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(ensemble_data, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    shutil.move(tmp_path, save_path)  # atomic on same filesystem
    print(f"\n  💾 Ensemble results saved to {save_path} (atomic write)")

    return ensemble, ensemble_data


if __name__ == "__main__":
    print("=" * 70)
    print("  NORU NHITS ENSEMBLE v1")
    print("  4 models × 7 timeframes = 28 NHITS trainings")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S WIB')}")
    print(f"  Device: {DEVICE}")
    print("=" * 70)

    os.makedirs(ENSEMBLE_DIR, exist_ok=True)

    # Phase 1: Train all 4 variants
    results = train_ensemble()

    if not results:
        print("[FATAL] No training results")
        sys.exit(1)

    # Phase 2: Compute ensemble
    ensemble, ensemble_data = compute_ensemble(results)

    print(f"\n{'=' * 70}")
    print(f"  ✅ ENSEMBLE COMPLETE — Ready for trading")
    print(f"{'=' * 70}")
