# Memoria causal del detector · resultado final

Los tres brazos usan pesos, tracker, cabeza, calibración y presupuesto 32 idénticos. Ambos paneles se predijeron y sellaron antes de abrir referencias.

## Panel 226 · emisor local exacto cronometrado

| Brazo | Localizados | TTC válido | MAE s [IC95 secuencia] | Episodios / máx ticks / IDs nunca match | Sin match/tick |
|---|---:|---:|---:|---:|---:|
| dual_16_16 | 181/226 | 171 | 4.320 [3.426, 5.300] | 959 / 8 / 849 | 30.806 |
| carry_previous | 191/226 | 183 | 4.254 [3.251, 5.296] | 945 / 8 / 814 | 30.806 |
| event_corrected_previous | 192/226 | 178 | 4.546 [3.800, 5.357] | 955 / 8 / 800 | 30.800 |

Comparaciones pareadas:

- `carry_previous` vs dual: localización común/gana/pierde 175/16/6; TTC válido 159/24/12; ΔMAE -0.057 s (IC95 [-0.555, 0.379]).
- `event_corrected_previous` vs dual: localización común/gana/pierde 175/17/6; TTC válido 155/23/16; ΔMAE +0.172 s (IC95 [-0.291, 0.617]).
- corrección vs arrastre: localización común/gana/pierde 189/3/2; TTC válido 170/8/13; ΔMAE +0.120 s (IC95 [-0.349, 0.629]).

## Panel 264 · segundo clip, control emparejado propio

| Brazo | Localizados | TTC válido | MAE s [IC95 secuencia] | Episodios / máx ticks / IDs nunca match | Sin match/tick |
|---|---:|---:|---:|---:|---:|
| dual_16_16 | 194/264 | 177 | 4.512 [3.334, 5.636] | 954 / 8 / 825 | 30.788 |
| carry_previous | 215/264 | 207 | 4.495 [3.442, 5.571] | 975 / 8 / 826 | 30.656 |
| event_corrected_previous | 213/264 | 203 | 4.357 [3.234, 5.504] | 954 / 8 / 804 | 30.669 |

Comparaciones pareadas:

- `carry_previous` vs dual: localización común/gana/pierde 194/21/0; TTC válido 171/36/6; ΔMAE -0.201 s (IC95 [-0.733, 0.329]).
- `event_corrected_previous` vs dual: localización común/gana/pierde 192/21/2; TTC válido 169/34/8; ΔMAE -0.112 s (IC95 [-0.353, 0.146]).
- corrección vs arrastre: localización común/gana/pierde 210/3/5; TTC válido 194/9/13; ΔMAE -0.016 s (IC95 [-0.427, 0.370]).

### Suplemento online exacto del panel 264

Este productor live se puntuó por separado; comparte implementación con el control offline, pero no se asume identidad numérica de propuestas.

| Brazo | Localizados | TTC válido | MAE s [IC95 secuencia] | p95 RAM→JSON ms [IC95 secuencia] |
|---|---:|---:|---:|---:|
| dual_16_16 | 194/264 | 179 | 4.476 [3.349, 5.577] | 16.510 [11.369, 21.770] |
| carry_previous | 215/264 | 208 | 4.722 [3.534, 5.894] | 15.627 [12.650, 16.777] |
| event_corrected_previous | 213/264 | 203 | 4.416 [3.305, 5.542] | 17.688 [14.083, 21.769] |

Comparaciones live pareadas:

- `carry_previous_vs_dual_16_16`: localización común/gana/pierde 194/21/0; TTC válido 174/34/5; ΔMAE +0.123 s (IC95 [-0.249, 0.471]).
- `event_corrected_previous_vs_dual_16_16`: localización común/gana/pierde 192/21/2; TTC válido 171/32/8; ΔMAE -0.019 s (IC95 [-0.317, 0.239]).
- `event_corrected_previous_vs_carry_previous`: localización común/gana/pierde 210/3/5; TTC válido 195/8/13; ΔMAE -0.214 s (IC95 [-0.633, 0.150]).

Los tres p95 puntuales RAM→JSON quedan por debajo de 20 ms. El IC95 por secuencia alcanza 21,770 ms para dual y 21,769 ms para corrección; sólo el arrastre queda completamente por debajo de 20 ms en esta réplica.

## Latencia online local · tres réplicas

| Brazo | p95 RAM→JSON por réplica (ms) | mediana p95 | p95 archivo→JSON por réplica (ms) | mediana p95 |
|---|---:|---:|---:|---:|
| dual_16_16 | 12.208, 11.216, 11.013 | 11.216 | 85.768, 49.936, 50.576 | 50.576 |
| carry_previous | 10.613, 9.975, 10.822 | 10.613 | 45.333, 42.018, 47.196 | 45.333 |
| event_corrected_previous | 14.144, 13.255, 14.360 | 14.144 | 50.601, 44.981, 49.424 | 49.424 |

Las tres réplicas conservaron emisiones exactamente iguales. El dual coincide exactamente con el emisor local congelado en 5.110 emisiones. Los percentiles son tiempos completos por tick; no son sumas de fases.

## Diferencia de productor en 226

El emisor GPU local exacto histórico da 181/226 localizados, 171 TTC y MAE 4.320 s. El replay offline de caché da 182/226, 171 TTC y MAE 4.325 s. La tabla primaria usa la salida exacta cronometrada; el replay queda como sensibilidad de archivo/GPU. Comparten implementación y funciones, pero no son numéricamente el mismo emisor de propuestas (grafo live frente a JSON/caché) y por eso se puntuaron por separado.

## Decisión

La memoria de un tick aumenta cobertura en ambos clips, pero la corrección analítica de centro/tamaño no supera al arrastre simple: retiene menos TTC y ningún IC95 de ΔMAE común separa cero. No se selecciona un nuevo modelo con dev20 expuesto.

Las pistas 'sin match' carecen de correspondencia con anotaciones TTC a IoU 0,5; no demuestran por sí solas objetos inexistentes porque el GT puede ser incompleto. Los JSON conservan precisión completa.
