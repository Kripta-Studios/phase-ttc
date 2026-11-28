# WP3 · Promedio de semillas sobre predicciones OOF

Informe generado desde `RESULTS.json`. Menor es mejor. Protocolo SHA-256 `048248561efddb2cdf64ae46585c50dcde4edf1cd3e6eb05208010ae7421ccbe`. No se usaron FCWD ni Test12.

## Veredicto

**PASA** la regla prerregistrada. En NOSAT, `MEAN_S7_S13_S21 - S7` = -0.695 [-0.910, -0.466] MiD. Bandas con empeoramiento concluyente: ninguna. Mejora en 30 de 40 secuencias (control descriptivo).

La media se hace sobre TTC fila a fila, no sobre pérdidas ni fases. La decisión excluye las 46 filas SAT, que se muestran aparte.

## Puntuaciones

| Brazo | ALL | NOSAT | SAT | FR ALL |
|---|---:|---:|---:|---:|
| S7 | 39.106 | 38.925 | 161.830 | 0/88744 (0.00000 %) |
| S13 | 39.057 | 38.903 | 135.315 | 0/88744 (0.00000 %) |
| S21 | 38.418 | 38.263 | 150.627 | 0/88744 (0.00000 %) |
| MEAN_S7_S13_S21 | 38.391 | 38.230 | 147.994 | 1/88744 (0.00113 %) |

La media de los tres Overall individuales en ALL es 38.860; la referencia previa es 38.86 y la diferencia absoluta 0.000 MiD.

## Contraste primario por banda (NOSAT)

| Componente | Diferencia [IC 95 %] |
|---|---:|
| Overall | -0.695 [-0.910, -0.466] |
| c | -1.156 [-1.562, -0.740] |
| s | -0.554 [-0.763, -0.373] |
| l | -0.027 [-0.563, +0.739] |
| n | +0.524 [-0.407, +1.836] |

## Controles descriptivos

| Comparador | ALL | NOSAT | SAT |
|---|---:|---:|---:|
| S7 | -0.715 [-0.939, -0.481] | -0.695 [-0.910, -0.466] | -13.836 [-21.396, -0.746] |
| S13 | -0.665 [-0.942, -0.400] | -0.673 [-0.949, -0.406] | +12.679 [-8.036, +26.836] |
| S21 | -0.027 [-0.251, +0.231] | -0.033 [-0.255, +0.223] | -2.632 [-10.016, +4.890] |

Hay una sola comparación confirmatoria, frente a S7 en NOSAT. Los controles frente a S13/S21 no cambian el veredicto y no se interpretan aisladamente.

## Caveat operativo: tasa de fallo

La regla estadística PASA sin cambios, pero el promedio crea una salida con `|TTC| < 0,1 s`, que el contrato oficial marca como fallo operativo. S7 no tiene fallos. La fila afectada se conserva en `RESULTS.json` y en el parquet.

| Brazo | Fila | Token | Secuencia | Pliegue | SAT | TTC (s) |
|---|---:|---|---|---:|---:|---:|
| MEAN_S7_S13_S21 | 14755 | `6h5yRW2LGc_004701_5414600000` | `6h5yRW2LGc` | 0 | false | -0.0318038 |

## Población, alineación y limitaciones

- Filas: ALL 88,744; NOSAT 88,698; SAT 46; 40 secuencias.
- Contrato de alineación: los NPZ históricos contienen `rows` y predicciones, no tokens embebidos. Los tokens, secuencias y pliegues se toman por índice de `train_inputs.npz`; cada job solo puede escribir filas cuyo `fold` coincide con su `F`, con cobertura exacta una vez por semilla. NPZ jobs contain row indices, not sample tokens.
- Predicciones OOF: `artifacts/sota_20261121/head_ideas/OOF_PREDICTIONS.parquet`, SHA-256 `d27368497241a3702c47a4b4b362a788c26a4d91b7172ca8966cba9f1fd1c94f`.
- Los productores RGB vieron las secuencias evaluadas; solo la cabeza es OOF. TRAIN40 es desarrollo expuesto. Esto no confirma generalización ni autoriza un envío al test.

## Huellas de las fuentes

| Fuente | SHA-256 |
|---|---|
| `train_inputs.npz` | `1af688cf3da1faa71ae71b0be18421d2c35f11a43ecc2b346534ad567bd9b65d` |
| `robust_work.npz` | `cb6f081f767bab42ad8ec78dcdc934c4620c7831feaa60e167589add0ca53b5b` |
| `RGB_ROBUST_CS__F0__S13.npz` | `0580941958c5ffb3ee581edc1a13b28121803109fa98ab734399e2fe1f53a938` |
| `RGB_ROBUST_CS__F0__S21.npz` | `96204b9fd55e83c7102b0a8387721b9e37b830add8623f33897cfd234902fbc1` |
| `RGB_ROBUST_CS__F0__S7.npz` | `82743c4aded37d279d24cca5705fa8be272b131ebec6181d3fdfc866e67f72cf` |
| `RGB_ROBUST_CS__F1__S13.npz` | `253058aa04ab139138a6a9ec96eb7f4eadc2216f55bdd3ff8465c528241ef316` |
| `RGB_ROBUST_CS__F1__S21.npz` | `ee96786e077f66718487d4f14e809b5d845feb60a920511ed5da15b05ac77bce` |
| `RGB_ROBUST_CS__F1__S7.npz` | `03bb343c585938f8d13ae4ea219639a41060ee09d49221fba6ca17b2b224b517` |
| `RGB_ROBUST_CS__F2__S13.npz` | `459901b9fe71183f293d68b7721b48f4da6dffdb76032910128a4ec31d62606c` |
| `RGB_ROBUST_CS__F2__S21.npz` | `007d262242c579f365c469835aa7a604b1723bbbd3282535af388fa01a2d2e34` |
| `RGB_ROBUST_CS__F2__S7.npz` | `f8122caf54697eb0d483522bf75e25cb5167db5f8e4d86cc092b1538927c480d` |
| `RGB_ROBUST_CS__F3__S13.npz` | `74b9340dd475da2da2eeb3ab69fd45c08ecb56285c0da936b03b71d8f191609b` |
| `RGB_ROBUST_CS__F3__S21.npz` | `8e9a1abc9e45280a8efcfdbc43fc68130613484d305806c1638b35352bccd055` |
| `RGB_ROBUST_CS__F3__S7.npz` | `425a18b250fb20d20d0c7391b10f0e5b58dd0ac1275ed427db467333880e93af` |
| `RGB_ROBUST_CS__F4__S13.npz` | `4b089204fa0feb3267f526f451aba7325d0bb3a46ff34568ae680818b8b3f5ca` |
| `RGB_ROBUST_CS__F4__S21.npz` | `bed39230247e8e5e27ccbeab68dacc7fea82549480021c0618442d4b340fbcd9` |
| `RGB_ROBUST_CS__F4__S7.npz` | `4000dacea0ed62952f5d6eff6932448536661f46fed3c7817b2896bd550a95cc` |
| recibo `F0_S13` | `bb2f2392e89a128816e6adb735beb932dc4b0995817475f088e465d1c9c31fab` |
| recibo `F0_S21` | `699bb3265582f58e18996255504b7df219cfe018fb76e84d5a1f0ade0e27a7b3` |
| recibo `F0_S7` | `124310d345ef966c84c2214753bc422823ef27f15cea44e88a01f5c9650e6a9f` |
| recibo `F1_S13` | `275caf2553d51a954252b771c0c380f21957c8f5f117f8fe9ac03413281efa65` |
| recibo `F1_S21` | `78f885f5f20f954bdc45cdffd07f14c4dfbd289a0f7c9df3e271da54db9cf7fa` |
| recibo `F1_S7` | `1af15afa8ea55f3380427b5403760a27a43b9f1465397d5e973561c99a307de1` |
| recibo `F2_S13` | `b1c4b0ca228d524b6465a3da2fb295743f31af1842ca09cad891082ed03ded61` |
| recibo `F2_S21` | `990a094805e26d73f743344e31af367308b907903f31155d07be3781ea8831f8` |
| recibo `F2_S7` | `449d4bc4a7530a0b6d78e40ccd782890cd319cb311cd5f2b5114c354e99922f4` |
| recibo `F3_S13` | `4ad4b8a564e6c8e0e8ff0a930d7afd2679fc715465e18aaed97d3ee75643bfce` |
| recibo `F3_S21` | `75777d0fc6c2f5eb484d66c8b3dbab8b1963536ff8ff0ccc3f5459c960c2ca3a` |
| recibo `F3_S7` | `bc2b38d3ac902ca416ebe9040574a4f119b4f5d1d213593ee43fb6d0509f8fcf` |
| recibo `F4_S13` | `ea8bf1a3351b7d51bce5cfeec1f9f1b5d863f083f92341375eb53f2bba536709` |
| recibo `F4_S21` | `f8240199121997efb9b0cb6f2c4c8b5d70cd05cb53f14965b70dc2af97ffab3e` |
| recibo `F4_S7` | `e94eeb15a25a0544ca6ead222931f7b24f69f2e26a077e32912e72b658b9896c` |
| código `geometry_robust/robust.py` | `d7215055165475bf449c319744c27aabc4d4ccccd5c9e17096359f7e614da26e` |
| código `phase_geometry/metrics.py` | `8dc9fabfc655ba9f4b11db5cbc393e3955ca9b7695e692509366c5d4d217f187` |
| código `run_seed_average.py` | `ee83a5511c9c50897f977a190ae29856366fdfb2f6144b1a50da224e0fc9aea2` |
| código `seed_average.py` | `bbff6c8121dcc7e33a5691cc4d5699ecdefc896b7e075a6d8e79b0fcaf3b69d5` |

La lista completa y el contrato de alineación también están en `artifacts/sota_20261121/head_ideas/MANIFEST.json`.

## Reproducción

```powershell
$env:OMP_NUM_THREADS='2'; $env:MKL_NUM_THREADS='2'; $env:OPENBLAS_NUM_THREADS='2'
.venv\Scripts\python.exe -m operational.head_ideas.run_seed_average
```
