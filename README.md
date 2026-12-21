# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-21T18:53:26.639196Z**
- Expanding time-series validation accuracy: **50.0%**
- Persistence baseline: **49.8%**
- Live 90-day direction accuracy: **48.2%** (591 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-21 | UP | +0.25% | 57.9% | 52.5% | 51.5% | HOLD |
| 6861.T | 2026-12-21 | UP | +0.43% | 60.2% | 50.0% | 48.0% | BUY |
| 7203.T | 2026-12-21 | DOWN | -0.61% | 70.1% | 46.5% | 52.0% | HOLD |
| 8035.T | 2026-12-21 | UP | +0.26% | 55.1% | 51.5% | 47.5% | HOLD |
| 9984.T | 2026-12-21 | UP | +0.99% | 59.4% | 48.0% | 47.5% | HOLD |
| AAPL | 2026-12-18 | UP | +0.30% | 62.5% | 50.0% | 45.5% | BUY |
| GOOGL | 2026-12-18 | DOWN | -0.20% | 52.4% | 52.5% | 48.5% | HOLD |
| MSFT | 2026-12-18 | UP | +0.82% | 75.2% | 48.5% | 48.0% | HOLD |
| NVDA | 2026-12-18 | UP | +0.09% | 50.9% | 51.5% | 55.0% | HOLD |
| TSLA | 2026-12-18 | DOWN | -0.08% | 53.3% | 49.0% | 54.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
