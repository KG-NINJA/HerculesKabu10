# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-25T16:31:00.202701Z**
- Expanding time-series validation accuracy: **51.0%**
- Persistence baseline: **49.8%**
- Live 90-day direction accuracy: **48.1%** (599 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-25 | UP | +0.09% | 50.0% | 53.5% | 52.0% | HOLD |
| 6861.T | 2026-12-25 | UP | +0.46% | 62.1% | 50.0% | 48.0% | BUY |
| 7203.T | 2026-12-25 | UP | +0.06% | 52.0% | 52.0% | 52.0% | HOLD |
| 8035.T | 2026-12-25 | UP | +0.27% | 50.9% | 53.5% | 47.0% | HOLD |
| 9984.T | 2026-12-25 | DOWN | -0.87% | 66.1% | 48.5% | 47.0% | HOLD |
| AAPL | 2026-12-24 | UP | +0.12% | 51.3% | 54.0% | 45.5% | HOLD |
| GOOGL | 2026-12-24 | UP | +0.19% | 56.4% | 50.5% | 48.0% | HOLD |
| MSFT | 2026-12-24 | DOWN | -0.35% | 66.4% | 49.5% | 49.5% | HOLD |
| NVDA | 2026-12-24 | DOWN | -0.44% | 57.3% | 44.5% | 55.0% | HOLD |
| TSLA | 2026-12-24 | UP | +0.23% | 53.7% | 54.5% | 53.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
