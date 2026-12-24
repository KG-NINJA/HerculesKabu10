# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-24T16:26:09.225370Z**
- Expanding time-series validation accuracy: **49.6%**
- Persistence baseline: **49.9%**
- Live 90-day direction accuracy: **48.2%** (599 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-24 | DOWN | -0.05% | 50.9% | 54.0% | 52.0% | HOLD |
| 6861.T | 2026-12-24 | UP | +0.74% | 67.8% | 51.0% | 48.5% | BUY |
| 7203.T | 2026-12-24 | UP | +0.05% | 53.1% | 46.0% | 51.5% | HOLD |
| 8035.T | 2026-12-24 | UP | +0.39% | 59.1% | 47.0% | 47.5% | HOLD |
| 9984.T | 2026-12-24 | DOWN | -1.15% | 69.1% | 47.5% | 47.5% | HOLD |
| AAPL | 2026-12-23 | DOWN | -0.14% | 50.3% | 50.5% | 45.0% | HOLD |
| GOOGL | 2026-12-23 | DOWN | -0.46% | 63.0% | 50.0% | 48.5% | SELL |
| MSFT | 2026-12-23 | UP | +0.15% | 53.7% | 51.0% | 49.5% | HOLD |
| NVDA | 2026-12-23 | UP | +0.21% | 57.0% | 46.5% | 55.0% | HOLD |
| TSLA | 2026-12-23 | DOWN | -0.17% | 55.4% | 53.0% | 54.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
