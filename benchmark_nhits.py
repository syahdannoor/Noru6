"""
NHITS Parameter Benchmark — Grid search for optimal M3 & M5 config
Tests: mlp_units, learning_rate, n_stacks, batch_size
Records: val_loss, val_mae, training time, param count
"""

import time
import json
import sys
from datetime import datetime
from mt5_connector import MT5Connector
from nhits_forecast import NHITSEngine, DEVICE

# ── Parameter grid ──────────────────────
GRID = {
    "M5": [
        # Baseline
        {"label": "Baseline",          "config": {}},
        # mlp_units
        {"label": "MLP [128,128]",     "config": {"mlp_units": [128, 128]}},
        {"label": "MLP [512,256]",     "config": {"mlp_units": [512, 256]}},
        {"label": "MLP [512,512]",     "config": {"mlp_units": [512, 512]}},
        {"label": "MLP [1024,512]",    "config": {"mlp_units": [1024, 512]}},
        # learning_rate
        {"label": "LR 0.0005",         "config": {"learning_rate": 0.0005}},
        {"label": "LR 0.0003",         "config": {"learning_rate": 0.0003}},
        # n_stacks
        {"label": "Stacks 2",          "config": {"n_stacks": 2}},
        {"label": "Stacks 4",          "config": {"n_stacks": 4}},
        # batch_size
        {"label": "Batch 32",          "config": {"batch_size": 32}},
        {"label": "Batch 128",         "config": {"batch_size": 128}},
    ],
    "M3": [
        {"label": "Baseline",          "config": {}},
        {"label": "MLP [128,128]",     "config": {"mlp_units": [128, 128]}},
        {"label": "MLP [512,256]",     "config": {"mlp_units": [512, 256]}},
        {"label": "MLP [512,512]",     "config": {"mlp_units": [512, 512]}},
        {"label": "MLP [1024,512]",    "config": {"mlp_units": [1024, 512]}},
        {"label": "LR 0.0005",         "config": {"learning_rate": 0.0005}},
        {"label": "LR 0.0003",         "config": {"learning_rate": 0.0003}},
        {"label": "Stacks 2",          "config": {"n_stacks": 2}},
        {"label": "Stacks 4",          "config": {"n_stacks": 4}},
        {"label": "Batch 32",          "config": {"batch_size": 32}},
        {"label": "Batch 128",         "config": {"batch_size": 128}},
    ],
}


def run_benchmark(timeframe: str, tests: list) -> list:
    """Run grid search for a timeframe. Returns list of result dicts."""
    cn = MT5Connector()
    if not cn.connect():
        print("[FATAL] Cannot connect to MT5")
        sys.exit(1)

    results = []

    print(f"\n{'='*60}")
    print(f"  BENCHMARK: {timeframe}")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}\n")

    for i, test in enumerate(tests):
        label = test["label"]
        config = dict(test["config"])
        config["timeframe"] = timeframe

        print(f"  [{i+1}/{len(tests)}] {label}...", end=" ", flush=True)

        try:
            e = NHITSEngine(config)
            t0 = time.time()
            ok = e.train(cn, force=True)
            elapsed = time.time() - t0

            n_params = sum(p.numel() for p in e.model.parameters()) if ok and e.model else 0
            v = e._last_val if hasattr(e, '_last_val') else {"val_loss": 999, "val_mae": 999}

            print(f"OK ({elapsed:.1f}s) loss={v['val_loss']} mae={v['val_mae']} params={n_params:,}")

            results.append({
                "timeframe": timeframe,
                "label": label,
                "config": config,
                "val_loss": v["val_loss"],
                "val_mae": v["val_mae"],
                "params": n_params,
                "time_s": round(elapsed, 1),
                "ready": ok,
            })

        except Exception as ex:
            print(f"ERROR: {ex}")
            results.append({
                "timeframe": timeframe,
                "label": label,
                "config": config,
                "val_loss": 999,
                "val_mae": 999,
                "params": 0,
                "time_s": 0,
                "ready": False,
                "error": str(ex),
            })

    cn.disconnect()
    return results


def print_table(results_m5, results_m3):
    """Print formatted comparison."""
    def _best(results, metric):
        valid = [r for r in results if r.get("ready") and r.get(metric) is not None]
        if not valid:
            return None
        if metric in ("val_loss", "val_mae", "time_s"):
            return min(valid, key=lambda r: r[metric])
        return max(valid, key=lambda r: r[metric])

    for tf, results in [("M5", results_m5), ("M3", results_m3)]:
        print(f"\n{'='*70}")
        print(f"  {tf} RESULTS")
        print(f"{'='*70}")
        print(f"  {'Label':<22} {'Params':<10} {'Time(s)':<8} {'val_loss':<10} {'val_mae':<10}")
        print(f"  {'─'*22} {'─'*10} {'─'*8} {'─'*10} {'─'*10}")

        for r in results:
            if not r.get("ready"):
                print(f"  {r['label']:<22} {'❌ FAILED':<45}")
                continue
            p = f"{r['params']:,}"
            print(f"  {r['label']:<22} {p:<10} {r['time_s']:<8} {r['val_loss']:<10} {r['val_mae']:<10}")

        # Find best
        best_loss = _best(results, "val_loss")
        best_mae = _best(results, "val_mae")
        best_time = _best(results, "time_s")

        print(f"  {'─'*60}")
        if best_loss: print(f"  🏆 Best val_loss: {best_loss['label']} ({best_loss['val_loss']})")
        if best_mae:  print(f"  🏆 Best val_mae:  {best_mae['label']} ({best_mae['val_mae']})")
        if best_time: print(f"  🏆 Fastest:       {best_time['label']} ({best_time['time_s']}s)")


if __name__ == "__main__":
    start_time = time.time()

    print(f"╔══════════════════════════════════════════╗")
    print(f"║   NHITS PARAMETER BENCHMARK             ║")
    print(f"║   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}                ║")
    print(f"║   Device: {str(DEVICE):<28s}║")
    print(f"╚══════════════════════════════════════════╝")

    # Run both benchmarks
    print(f"\nRANGKAIAN PARAMETER per test:")
    print(f"  {len(GRID['M5'])} tests × M5")
    print(f"  {len(GRID['M3'])} tests × M3")
    print(f"  Total: {len(GRID['M5']) + len(GRID['M3'])} training run")

    results_m5 = run_benchmark("M5", GRID["M5"])
    results_m3 = run_benchmark("M3", GRID["M3"])

    # Print results
    print_table(results_m5, results_m3)

    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"  Total benchmark time: {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"{'='*70}")

    # Save to file
    output = {
        "timestamp": datetime.now().isoformat(),
        "device": str(DEVICE),
        "total_time_s": round(total_time, 1),
        "results": {"M5": results_m5, "M3": results_m3},
    }
    with open("nhits_benchmark.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n✅ Results saved to nhits_benchmark.json")
