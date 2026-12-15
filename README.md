# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-15T06:32:45.499670Z**
- Expanding time-series validation accuracy: **48.9%**
- Persistence baseline: **49.8%**
- Live 90-day direction accuracy: **48.5%** (583 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-14 | UP | +0.20% | 59.0% | 51.0% | 52.5% | HOLD |
| 6861.T | 2026-12-14 | DOWN | -0.18% | 53.4% | 52.5% | 49.0% | HOLD |
| 7203.T | 2026-12-14 | UP | +0.15% | 60.3% | 48.0% | 52.0% | HOLD |
| 8035.T | 2026-12-14 | UP | +0.63% | 56.4% | 51.0% | 48.0% | HOLD |
| 9984.T | 2026-12-14 | DOWN | -0.30% | 52.9% | 44.5% | 47.5% | HOLD |
| AAPL | 2026-12-14 | UP | +0.12% | 57.6% | 47.0% | 45.0% | HOLD |
| GOOGL | 2026-12-14 | UP | +0.51% | 59.6% | 48.0% | 48.5% | HOLD |
| MSFT | 2026-12-14 | UP | +0.13% | 54.9% | 47.5% | 48.0% | HOLD |
| NVDA | 2026-12-14 | UP | +1.83% | 64.9% | 48.5% | 54.0% | HOLD |
| TSLA | 2026-12-14 | DOWN | -0.13% | 50.8% | 50.5% | 53.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
