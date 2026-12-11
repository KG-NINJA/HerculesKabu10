# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-11T02:33:10.757487Z**
- Expanding time-series validation accuracy: **50.0%**
- Persistence baseline: **49.6%**
- Live 90-day direction accuracy: **48.0%** (583 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-10 | UP | +0.11% | 59.5% | 54.0% | 52.0% | HOLD |
| 6861.T | 2026-12-10 | DOWN | -0.26% | 54.8% | 51.5% | 49.5% | HOLD |
| 7203.T | 2026-12-10 | UP | +0.28% | 66.3% | 51.0% | 52.0% | HOLD |
| 8035.T | 2026-12-10 | UP | +0.35% | 54.0% | 53.0% | 47.5% | HOLD |
| 9984.T | 2026-12-10 | DOWN | -0.24% | 55.7% | 45.0% | 47.5% | HOLD |
| AAPL | 2026-12-10 | DOWN | -0.15% | 61.5% | 48.0% | 44.5% | HOLD |
| GOOGL | 2026-12-10 | DOWN | -0.24% | 59.2% | 49.0% | 47.5% | HOLD |
| MSFT | 2026-12-10 | UP | +0.06% | 51.4% | 47.5% | 47.5% | HOLD |
| NVDA | 2026-12-10 | UP | +1.63% | 65.0% | 45.5% | 54.5% | HOLD |
| TSLA | 2026-12-10 | UP | +0.46% | 56.0% | 56.0% | 53.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
