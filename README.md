# NOROSHI / HerculesKabu10

Auditable next-session stock direction research pipeline for five US and five Japanese equities.

- Status: **healthy**
- Generated: **2026-12-28T19:58:56.168657Z**
- Expanding time-series validation accuracy: **50.1%**
- Persistence baseline: **49.7%**
- Live 90-day direction accuracy: **48.5%** (594 evaluated)
- Dashboard: <https://kg-ninja.github.io/HerculesKabu10/>

## Latest official forecast

| Ticker | Data as-of | Direction | Estimated return | Model confidence | Walk-forward | Baseline | Research signal |
|---|---:|---:|---:|---:|---:|---:|---:|
| 6758.T | 2026-12-28 | DOWN | -0.05% | 52.6% | 53.5% | 52.5% | HOLD |
| 6861.T | 2026-12-28 | UP | +0.26% | 57.5% | 52.5% | 47.5% | HOLD |
| 7203.T | 2026-12-28 | UP | +0.31% | 62.7% | 51.0% | 51.5% | HOLD |
| 8035.T | 2026-12-28 | DOWN | -0.82% | 65.6% | 50.5% | 47.0% | SELL |
| 9984.T | 2026-12-28 | UP | +0.29% | 51.0% | 46.5% | 47.0% | HOLD |
| AAPL | 2026-12-24 | UP | +0.08% | 53.6% | 52.5% | 45.5% | HOLD |
| GOOGL | 2026-12-24 | UP | +0.22% | 57.6% | 50.0% | 48.0% | HOLD |
| MSFT | 2026-12-24 | DOWN | -0.18% | 55.5% | 47.0% | 49.5% | HOLD |
| NVDA | 2026-12-24 | DOWN | -0.58% | 59.5% | 47.0% | 55.0% | HOLD |
| TSLA | 2026-12-24 | DOWN | -0.06% | 52.0% | 50.5% | 53.5% | HOLD |

## Reliability policy

- Refresh OHLCV data before every forecast and reject stale downloaded data before it can overwrite cache.
- Exclude an unfinished same-day bar.
- Retrain deterministic LightGBM models on every run; legacy pickle files are ignored.
- Validate with expanding time-series splits and a one-session gap, against a persistence baseline.
- Archive predictions immutably and score them only after the next completed session is available.
- Treat `confidence` as a model class probability, not a historical hit rate.
- Exclude legacy stale-cache predictions from live accuracy.

This repository is research software. It does not provide investment advice, profit guarantees, or automatic trading.
