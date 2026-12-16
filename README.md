# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-16T04:16:58.228011Z**
- Expanding time-series validation accuracy: **49.5%**
- Persistence baseline: **49.8%**
- Live 90-day direction accuracy: **48.4%** (581 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-15 | UP | +0.68% | 75.5% | 52.0% | 52.0% | BUY |
| 6861.T | 2026-12-15 | DOWN | -0.46% | 60.6% | 54.0% | 48.5% | SELL |
| 7203.T | 2026-12-15 | UP | +0.05% | 53.6% | 47.5% | 51.5% | HOLD |
| 8035.T | 2026-12-15 | UP | +0.51% | 55.8% | 48.5% | 47.5% | HOLD |
| 9984.T | 2026-12-15 | DOWN | -2.12% | 73.2% | 46.5% | 47.0% | HOLD |
| AAPL | 2026-12-15 | DOWN | -0.07% | 61.2% | 52.5% | 45.5% | SELL |
| GOOGL | 2026-12-15 | DOWN | -0.11% | 54.8% | 46.5% | 49.0% | HOLD |
| MSFT | 2026-12-15 | UP | +0.83% | 64.1% | 50.0% | 48.5% | BUY |
| NVDA | 2026-12-15 | UP | +0.06% | 51.4% | 46.5% | 54.5% | HOLD |
| TSLA | 2026-12-15 | UP | +0.18% | 51.3% | 50.5% | 54.0% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
