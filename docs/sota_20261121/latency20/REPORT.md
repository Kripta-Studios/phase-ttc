# Batch-1 latency result

The `<20 ms p95` objective is **not met** by the existing MonoDGP route.

At 640×384 BF16, full-path p95 was **861.40 ms** (median 763.48 ms).
Even the narrower RGB-ready boundary was **774.34 ms p95**. MonoDGP alone was
the dominant component at **578.59 ms p95**, so a head-only or tracker-only
claim would be misleading.

The 320×192 arm was a meaningful systems optimization but remained far from
the target: full-path p95 fell to **725.15 ms** and median to **549.13 ms**.
That is a 15.8% p95 reduction and a 28.1% median reduction. RGB-ready p95 was
651.76 ms. Because this changes detector input scale without a precision study,
it is an engineering feasibility arm, not a P0 replacement.

Stage p95 values (ms):

| Stage | BF16 640×384 | BF16 320×192 |
|---|---:|---:|
| RGB tar/JPEG decode | 87.43 | 78.83 |
| Resize + normalize | 107.80 | 44.53 |
| Host → GPU + sync | 4.16 | 3.62 |
| MonoDGP forward + sync | 578.59 | 529.21 |
| Compact decode/postprocess | 18.22 | 18.14 |
| Event-plane projection | 25.49 | 18.38 |
| Persistent tracker | 52.16 | 62.38 |
| TTC + emission | 0.43 | 0.44 |
| Full path | **861.40** | **725.15** |

The TTC arithmetic is cheap, but that does not establish end-to-end latency.
The current bottleneck is the portable PyTorch MonoDGP implementation, followed
by CPU RGB preparation and quadratic Python association for 32 proposals.
Reaching 20 ms needs a different detector/runtime (for example a TensorRT
one-stage 2D detector at validated resolution) and a dedicated-GPU rerun. It
cannot be obtained honestly through precision flags or head optimization alone.

Limitations: eleven measured frames give only a small p95 sample; the host was
not isolated; no sensor transport was measurable; the geometry TTC output is a
causal service-path surrogate and was not scored for accuracy here; no label or
reserved evaluation data was opened.

