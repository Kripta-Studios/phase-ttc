# WP7 · Protocolo de confirmación temporal dev20

Congelado el 2026-11-29 antes de consultar referencias del segundo clip.

- Población nominal: los mismos 20 IDs dev20.
- Segundo clip: 16 instantes a 100 ms, ningún timestamp/RGB compartido con el panel inicial;
  embargo entre extremos `>=1 s` si existe candidato, semilla 20261130.
- Selección: metadata pública de reloj/RGB únicamente; soportes, relajaciones y exclusiones se
  fijan en `tokens.json` antes de inferencia.
- Productor, top-32, trackers, cabezas y constantes idénticos al primer panel.
- Calibrador: modelo piloto12 SHA-256
  `9d201f9e23fbf49cafb3bab8aa450b8f3917076022049d3357ec985ab7e0dcde`, sin ajuste.
- Orden: asociación sellada; calibración sellada; referencias DNF exactas; scoring.
- Incertidumbre: bootstrap de 10.000 réplicas, secuencia completa, semilla 20261130.

Este panel es repetición temporal en los mismos recorridos TRAIN40 históricamente expuestos. No
es OOF ni validación externa y no modifica los resultados o gates del primer panel.
