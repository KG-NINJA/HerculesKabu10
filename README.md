# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-08T21:19:07.290803Z**
- Expanding time-series validation accuracy: **49.2%**
- Persistence baseline: **49.7%**
- Live 90-day direction accuracy: **48.5%** (592 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-08 | DOWN | -0.47% | 62.5% | 55.5% | 52.5% | SELL |
| 6861.T | 2026-12-08 | DOWN | -0.13% | 55.1% | 52.0% | 49.5% | HOLD |
| 7203.T | 2026-12-08 | UP | +0.20% | 59.7% | 48.0% | 52.0% | HOLD |
| 8035.T | 2026-12-08 | DOWN | -1.16% | 63.4% | 49.0% | 47.0% | HOLD |
| 9984.T | 2026-12-08 | DOWN | -1.23% | 62.4% | 46.5% | 48.0% | HOLD |
| AAPL | 2026-12-08 | UP | +0.48% | 69.8% | 51.0% | 45.0% | BUY |
| GOOGL | 2026-12-08 | DOWN | -0.13% | 54.1% | 45.5% | 47.0% | HOLD |
| MSFT | 2026-12-08 | UP | +0.37% | 56.6% | 50.0% | 47.5% | HOLD |
| NVDA | 2026-12-08 | UP | +1.05% | 61.3% | 45.5% | 55.5% | HOLD |
| TSLA | 2026-12-08 | UP | +1.22% | 67.2% | 49.0% | 53.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
