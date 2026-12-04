# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-04T17:54:17.174039Z**
- Expanding time-series validation accuracy: **49.4%**
- Persistence baseline: **49.4%**
- Live 90-day direction accuracy: **49.0%** (588 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-04 | DOWN | -0.32% | 57.5% | 55.5% | 51.5% | HOLD |
| 6861.T | 2026-12-04 | UP | +0.71% | 68.2% | 53.0% | 49.0% | BUY |
| 7203.T | 2026-12-04 | DOWN | -0.24% | 56.2% | 48.5% | 52.0% | HOLD |
| 8035.T | 2026-12-04 | DOWN | -0.72% | 64.3% | 45.5% | 46.5% | HOLD |
| 9984.T | 2026-12-04 | UP | +1.88% | 64.9% | 45.5% | 48.5% | HOLD |
| AAPL | 2026-12-03 | DOWN | -0.17% | 62.1% | 55.0% | 44.5% | SELL |
| GOOGL | 2026-12-03 | UP | +0.67% | 67.3% | 49.0% | 47.0% | HOLD |
| MSFT | 2026-12-03 | DOWN | -0.05% | 56.2% | 47.5% | 47.5% | HOLD |
| NVDA | 2026-12-03 | DOWN | -0.13% | 52.6% | 46.5% | 54.5% | HOLD |
| TSLA | 2026-12-03 | DOWN | -1.40% | 72.7% | 47.5% | 53.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
