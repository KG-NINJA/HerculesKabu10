# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-22T16:41:19.045587Z**
- Expanding time-series validation accuracy: **50.1%**
- Persistence baseline: **50.0%**
- Live 90-day direction accuracy: **48.0%** (596 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-22 | UP | +0.68% | 77.6% | 55.0% | 52.0% | BUY |
| 6861.T | 2026-12-22 | UP | +0.60% | 72.1% | 50.5% | 48.0% | BUY |
| 7203.T | 2026-12-22 | DOWN | -0.52% | 75.7% | 52.5% | 52.0% | SELL |
| 8035.T | 2026-12-22 | UP | +0.12% | 53.6% | 51.0% | 48.0% | HOLD |
| 9984.T | 2026-12-22 | DOWN | -1.93% | 72.5% | 49.0% | 47.5% | HOLD |
| AAPL | 2026-12-21 | UP | +0.39% | 63.5% | 51.0% | 45.5% | BUY |
| GOOGL | 2026-12-21 | UP | +0.06% | 50.3% | 52.0% | 48.5% | HOLD |
| MSFT | 2026-12-21 | UP | +0.05% | 53.6% | 46.5% | 48.5% | HOLD |
| NVDA | 2026-12-21 | DOWN | -0.30% | 52.7% | 43.5% | 55.5% | HOLD |
| TSLA | 2026-12-21 | UP | +0.16% | 50.0% | 50.5% | 54.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
