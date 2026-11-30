# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-11-30T22:27:20.299323Z**
- Expanding time-series validation accuracy: **50.2%**
- Persistence baseline: **49.2%**
- Live 90-day direction accuracy: **49.0%** (573 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-11-30 | UP | +0.09% | 56.1% | 55.0% | 51.5% | HOLD |
| 6861.T | 2026-11-30 | UP | +0.52% | 61.5% | 55.0% | 48.5% | BUY |
| 7203.T | 2026-11-30 | UP | +0.67% | 64.1% | 45.5% | 52.0% | HOLD |
| 8035.T | 2026-11-30 | DOWN | -0.78% | 61.9% | 49.0% | 46.5% | HOLD |
| 9984.T | 2026-11-30 | UP | +0.48% | 54.6% | 48.5% | 48.5% | HOLD |
| AAPL | 2026-11-30 | UP | +0.13% | 52.6% | 53.0% | 44.0% | HOLD |
| GOOGL | 2026-11-30 | DOWN | -0.36% | 50.6% | 48.0% | 47.5% | HOLD |
| MSFT | 2026-11-30 | UP | +0.25% | 54.4% | 45.0% | 48.0% | HOLD |
| NVDA | 2026-11-30 | UP | +1.17% | 60.4% | 50.5% | 54.5% | HOLD |
| TSLA | 2026-11-30 | DOWN | -0.26% | 55.3% | 52.5% | 51.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
