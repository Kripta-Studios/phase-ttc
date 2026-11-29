# Causal track readout on RGB and box predictions

The unchanged RGB and geometry predictor scored **40.6735 Overall MiD** on 69,448 labeled development queries from 32 sequences. Taking the median of current and time-adjusted earlier predictions from the same supplied track increased Overall MiD to **43.8356**. The paired difference was **+3.1621** (95% sequence-bootstrap interval **+2.2654 to +4.0450**). Lower is better. Both scores agreed with the pinned benchmark scoring program.

| Measurement | Upstream | With readout |
|---|---:|---:|
| Mean absolute TTC error (s) | 1.2593 | 1.6665 |
| Critical band MiD (0–3 s) | 49.9004 | 53.5933 |
| Short band MiD (3–6 s) | 30.0495 | 33.6025 |
| Long band MiD (6–10 s) | 34.1786 | 36.8198 |
| Negative band MiD | 32.9059 | 32.7625 |
| Failed or invalid estimates | 0 | 0 |

61,665 queries used earlier predictions. The development gate failed. Retain the upstream output. This comparison used historically exposed development sequences, supplied track identities and a longer effective observation history. The eight reserved sequences were excluded.

In a post hoc diagnostic, 22 readouts exceeded 60 s in absolute value, compared with zero upstream predictions. Inverting a median phase near zero can amplify a small phase change into a very large TTC. The maximum absolute estimate reached 17,970 s. This also illustrates why the separate error in seconds matters alongside the official phase-space score. [Diagnostic counts](ERROR_ANALYSIS.json)

Reproduce with the archived WP2 predictions in place:

```sh
python -m operational.track_readout.evaluate --dataset "$PHASE_TTC_GARLTTC_DATASET" --benchmark "$PHASE_TTC_GARLTTC_BENCHMARK"
```

[Frozen protocol](PROTOCOL.md) · [Machine-readable scores, sequence breakdown and hashes](RESULTS.json)
