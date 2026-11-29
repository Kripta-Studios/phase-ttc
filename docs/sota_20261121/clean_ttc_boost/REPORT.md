# Boosting causal de cajas · resultado

Veredicto: **mejora real interna**. Comparación caja-con-caja sobre 32 secuencias de desarrollo; no compara ni desplaza al ganador RGB.

| Condición | Boost MiD | Control MiD | Δ boost−control [IC 95 %] | Invalids boost/control |
|---|---:|---:|---:|---:|
| Limpia | 44.9006 | 46.1391 | -1.2385 [-2.0230, -0.4532] | 0/0 |
| Jitter 5 % | 124.0085 | 136.1576 | -12.1490 [-13.5627, -10.8177] | 0/0 |

Los pesos por banda se derivaron dentro de cada train fold. Se leyó el manifiesto de identidades TRAIN40 para aplicar la partición, pero las variables geométricas y etiquetas se materializaron sólo tras filtrar dev32. Cero filas selladas entraron en features, etiquetas, ajuste, predicción o scoring. No hubo búsqueda de hiperparámetros ni lectura de RGB, eventos o cachés de productor.
