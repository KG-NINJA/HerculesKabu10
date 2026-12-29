# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-29T17:11:28.232305Z**
- Expanding time-series validation accuracy: **50.8%**
- Persistence baseline: **49.8%**
- Live 90-day direction accuracy: **48.8%** (594 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-29 | UP | +0.30% | 56.8% | 57.5% | 52.5% | HOLD |
| 6861.T | 2026-12-29 | UP | +0.22% | 56.1% | 52.5% | 48.0% | HOLD |
| 7203.T | 2026-12-29 | DOWN | -0.12% | 57.0% | 49.5% | 51.5% | HOLD |
| 8035.T | 2026-12-29 | UP | +0.60% | 60.8% | 49.0% | 47.0% | HOLD |
| 9984.T | 2026-12-29 | UP | +1.25% | 68.9% | 45.5% | 47.0% | HOLD |
| AAPL | 2026-12-28 | DOWN | -0.05% | 53.3% | 53.5% | 45.0% | HOLD |
| GOOGL | 2026-12-28 | DOWN | -0.38% | 57.9% | 48.5% | 48.0% | HOLD |
| MSFT | 2026-12-28 | DOWN | -0.09% | 57.1% | 48.5% | 49.0% | HOLD |
| NVDA | 2026-12-28 | DOWN | -0.44% | 54.8% | 49.0% | 55.5% | HOLD |
| TSLA | 2026-12-28 | UP | +0.19% | 51.2% | 54.5% | 54.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
