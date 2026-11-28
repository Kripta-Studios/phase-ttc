# WP7 · Control técnico del detector aprendido

Control descriptivo sobre las 12 secuencias del piloto no vistas por este checkpoint. Son desarrollo históricamente expuesto: **no es OOF32** y no se abrió la reserva.

| IoU | Brazo | Propuestas | Localizadas | Cobertura | TTC GEO | TTC CS |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | learned | 3072 | 73/165 | 44.24% | 29 | 29 |
| 0.5 | motion | 1951 | 17/165 | 10.30% | 7 | 7 |
| 0.5 | pilot | 1838 | 16/165 | 9.70% | 3 | 3 |
| 0.3 | learned | 3072 | 141/165 | 85.45% | 59 | 59 |
| 0.3 | motion | 1951 | 42/165 | 25.45% | 15 | 15 |
| 0.3 | pilot | 1838 | 39/165 | 23.64% | 12 | 12 |

## Coste observado

- 192 imágenes, 179.9 s de bucle GPU; mediana forward 598.0 ms/imagen.
- VRAM reservada pico: 358.0 MiB; checkpoint: 498.5 MB.
- Adaptación causal CPU: 437.9 s para proyección, top-32, tracking y cabezas TTC.
- Un proceso por etapa, sin entrenamiento ni copias adicionales de medios.

## Integridad

- Predicciones adaptadas: `d53e3da3ddc9aaa545fd2f3fd58ed92c7dc89c2ba485831fe992540767209523`.
- Inferencia label-free: `c3bb13a1b621d4d0cb21dc9b58e60446609249c3d2e4267c1e2e7d1a3a41c410`.
- Protocolo, código, configuración, checkpoint, calendario, tokens, calibración, RGB y cabezas TTC quedaron ligados al sello antes de cargar referencias.
