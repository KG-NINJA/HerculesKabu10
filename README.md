# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-31T17:07:41.243249Z**
- Expanding time-series validation accuracy: **50.3%**
- Persistence baseline: **49.9%**
- Live 90-day direction accuracy: **49.4%** (589 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-30 | UP | +0.15% | 54.7% | 58.0% | 53.0% | HOLD |
| 6861.T | 2026-12-30 | DOWN | -0.08% | 50.2% | 53.5% | 47.5% | HOLD |
| 7203.T | 2026-12-30 | UP | +0.29% | 62.5% | 52.0% | 52.0% | BUY |
| 8035.T | 2026-12-30 | UP | +0.65% | 61.2% | 47.0% | 46.5% | HOLD |
| 9984.T | 2026-12-30 | UP | +0.97% | 65.6% | 46.5% | 47.0% | HOLD |
| AAPL | 2026-12-30 | DOWN | -0.05% | 51.4% | 50.5% | 45.5% | HOLD |
| GOOGL | 2026-12-30 | DOWN | -0.44% | 67.5% | 49.5% | 48.5% | HOLD |
| MSFT | 2026-12-30 | DOWN | -0.23% | 56.9% | 47.5% | 49.0% | HOLD |
| NVDA | 2026-12-30 | DOWN | -0.43% | 55.7% | 47.0% | 55.5% | HOLD |
| TSLA | 2026-12-30 | UP | +0.25% | 52.8% | 51.5% | 54.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
