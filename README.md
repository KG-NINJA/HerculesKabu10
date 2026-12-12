# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-12T02:24:25.939972Z**
- Expanding time-series validation accuracy: **48.9%**
- Persistence baseline: **49.8%**
- Live 90-day direction accuracy: **48.2%** (593 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-11 | DOWN | -0.31% | 59.5% | 54.5% | 52.5% | HOLD |
| 6861.T | 2026-12-11 | DOWN | -0.09% | 57.0% | 52.0% | 49.5% | HOLD |
| 7203.T | 2026-12-11 | UP | +0.22% | 61.4% | 46.5% | 52.0% | HOLD |
| 8035.T | 2026-12-11 | UP | +0.65% | 61.5% | 49.5% | 48.0% | HOLD |
| 9984.T | 2026-12-11 | DOWN | -1.12% | 65.0% | 48.0% | 47.5% | HOLD |
| AAPL | 2026-12-11 | DOWN | -0.33% | 62.6% | 48.0% | 45.0% | HOLD |
| GOOGL | 2026-12-11 | UP | +0.30% | 62.2% | 45.5% | 48.0% | HOLD |
| MSFT | 2026-12-11 | DOWN | -0.36% | 60.0% | 48.5% | 47.5% | HOLD |
| NVDA | 2026-12-11 | UP | +0.25% | 53.1% | 45.0% | 54.5% | HOLD |
| TSLA | 2026-12-11 | DOWN | -0.40% | 56.8% | 51.5% | 53.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
