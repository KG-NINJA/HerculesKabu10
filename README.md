# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-07T22:46:47.664635Z**
- Expanding time-series validation accuracy: **48.6%**
- Persistence baseline: **49.7%**
- Live 90-day direction accuracy: **48.9%** (593 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-07 | DOWN | -0.42% | 59.5% | 51.0% | 52.0% | HOLD |
| 6861.T | 2026-12-07 | UP | +0.20% | 53.1% | 53.5% | 49.5% | HOLD |
| 7203.T | 2026-12-07 | DOWN | -0.11% | 56.7% | 46.0% | 52.5% | HOLD |
| 8035.T | 2026-12-07 | DOWN | -1.05% | 67.3% | 46.5% | 47.0% | HOLD |
| 9984.T | 2026-12-07 | UP | +1.25% | 60.7% | 45.5% | 48.5% | HOLD |
| AAPL | 2026-12-07 | DOWN | -0.05% | 51.6% | 51.5% | 45.0% | HOLD |
| GOOGL | 2026-12-07 | UP | +0.21% | 58.7% | 46.0% | 47.0% | HOLD |
| MSFT | 2026-12-07 | DOWN | -0.05% | 52.2% | 52.5% | 47.5% | HOLD |
| NVDA | 2026-12-07 | UP | +0.26% | 52.4% | 45.0% | 55.5% | HOLD |
| TSLA | 2026-12-07 | UP | +1.89% | 75.8% | 49.0% | 52.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
