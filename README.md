# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-23T16:32:06.150400Z**
- Expanding time-series validation accuracy: **49.4%**
- Persistence baseline: **50.1%**
- Live 90-day direction accuracy: **48.2%** (600 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-23 | DOWN | -0.12% | 52.5% | 52.0% | 52.0% | HOLD |
| 6861.T | 2026-12-23 | UP | +0.25% | 59.4% | 52.0% | 48.5% | HOLD |
| 7203.T | 2026-12-23 | UP | +0.08% | 54.1% | 50.5% | 52.0% | HOLD |
| 8035.T | 2026-12-23 | DOWN | -0.51% | 56.4% | 48.5% | 48.0% | HOLD |
| 9984.T | 2026-12-23 | DOWN | -0.40% | 61.9% | 47.0% | 48.0% | HOLD |
| AAPL | 2026-12-22 | UP | +0.17% | 52.0% | 45.5% | 45.5% | HOLD |
| GOOGL | 2026-12-22 | DOWN | -0.11% | 58.3% | 50.5% | 49.0% | HOLD |
| MSFT | 2026-12-22 | DOWN | -0.24% | 59.1% | 50.5% | 48.5% | HOLD |
| NVDA | 2026-12-22 | DOWN | -1.34% | 67.9% | 45.5% | 55.5% | HOLD |
| TSLA | 2026-12-22 | DOWN | -0.62% | 63.0% | 52.0% | 54.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
