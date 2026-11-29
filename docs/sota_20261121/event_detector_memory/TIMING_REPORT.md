# Latencia online real de memoria causal

## Resultado principal: calendario 226

Se ejecutaron tres réplicas contrabalanceadas, cada una con 160 ticks medidos por
brazo (20 secuencias × 8), después de ocho ticks de warm-up por secuencia. La
frontera primaria cubre paquete causal ya en RAM → raster → dos redes CUDA →
selección → `ScalarCostTracker` → `GEO_LEARNED` → JSON.

| Brazo | p95 RAM→JSON, tres réplicas (ms) | Mediana p95 (ms) | p95 archivo→JSON, tres réplicas (ms) | Localizados | TTC válido | MAE (s) |
|---|---:|---:|---:|---:|---:|---:|
| dual 16+16 | 12.208 / 11.216 / 11.013 | 11.216 | 85.768 / 49.936 / 50.576 | 181/226 | 171 | 4.320 |
| carry previous | 10.613 / 9.975 / 10.822 | 10.613 | 45.333 / 42.018 / 47.196 | 191/226 | 183 | 4.254 |
| event-corrected previous | 14.144 / 13.255 / 14.360 | 14.144 | 50.601 / 44.981 / 49.424 | 192/226 | 178 | 4.546 |

Los nueve p95 RAM→JSON y sus IC95 por bootstrap de secuencias quedan por debajo de
20 ms. Las emisiones de las tres réplicas son idénticas. El control reproduce
exactamente el anterior emisor online optimizado: 160/160 ticks, 5.110 emisiones,
cero diferencias de cajas, disponibilidad TTC o valores TTC.

Carry gana 16 localizaciones y pierde 6 frente al control; ofrece 24 TTC válidos
nuevos y pierde 12. En soporte TTC común, ΔMAE = −0.057 s, IC95
[−0.555, 0.379]. La corrección analítica no supera carry: en soporte común
corrected−carry = +0.120 s, IC95 [−0.349, 0.629], y produce cinco TTC válidos
menos en total (178 frente a 183).

El primer p95 de archivo del control incluye el estado frío de caché del primer
brazo de toda la campaña; por eso se reportan los tres puntos y el orden latino,
sin mezclar 480 ticks como independientes.

## Suplemento live: calendario temporal 264

Se hizo una réplica separada de 160 ticks por brazo, sellada antes de abrir GT.

| Brazo | p95 RAM→JSON (ms) | IC95 por secuencia (ms) | p95 archivo→JSON (ms) | Localizados | TTC válido | MAE (s) |
|---|---:|---:|---:|---:|---:|---:|
| dual 16+16 | 16.510 | [11.369, 21.770] | 116.408 | 194/264 | 179 | 4.476 |
| carry previous | 15.627 | [12.650, 16.777] | 62.613 | 215/264 | 208 | 4.722 |
| event-corrected previous | 17.688 | [14.083, 21.769] | 68.721 | 213/264 | 203 | 4.416 |

Los tres estimadores puntuales quedan bajo 20 ms, pero los IC95 de control y
corrected cruzan 20 ms. Por tanto este suplemento no demuestra el límite de 20 ms
con incertidumbre de ruta.

El productor live 264 no es numéricamente idéntico al productor offline batch/caché:
comparten pesos, selección, tracker y cabeza, pero el live usa grafo CUDA por tick.
Se puntuó por ello la salida live exacta por separado; no se atribuyen las
diferencias live/caché a la memoria.

## Integridad y límites

- Sin cloud, entrenamiento, Test12 ni datos reservados.
- Referencias abiertas sólo después de verificar cada sello blind.
- GPU local RTX 5070 Ti Laptop; 226 empezó/terminó a 74 °C y 264 a 75/76 °C.
- Wall clock: `time.perf_counter_ns`; las regiones CUDA sincronizan antes/después.
- Percentiles de tick completo, nunca suma de percentiles de etapas.
- Desarrollo expuesto; no es evidencia confirmatoria ni afirmación de seguridad.

