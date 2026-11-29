# WP7 · Protocolo del follow-up de tracking

Preregistrado antes de cargar referencias. El método, constantes, población y criterios de éxito
son los congelados en `DESIGN.md`.

- Entrada: inferencia MonoDGP label-free existente SHA-256
  `c3bb13a1b621d4d0cb21dc9b58e60446609249c3d2e4267c1e2e7d1a3a41c410`.
- Población: las mismas doce secuencias, 16 instantes por secuencia, ocho de historia y ocho
  puntuados; 96 instantes y 165 observaciones GT. Ninguna secuencia reservada.
- Propuestas: proyección y ranking top-32 idénticos al control aprendido. Solo cambia la
  asociación causal. No se emiten cajas predichas sin medición.
- Comparador: tracker original sellado SHA-256 de predicciones
  `d53e3da3ddc9aaa545fd2f3fd58ed92c7dc89c2ba485831fe992540767209523`.
- Métricas: localización IoU 0,5/0,3, TTC de ambas cabezas, soporte común/nuevo/perdido, MAE de
  cada partición, cambios de ID y bootstrap pareado por secuencia con 10.000 réplicas y semilla
  20261129.
- El sello liga protocolo, diseño, tracker, runner, configuración, calendario, inferencia,
  tokens y checkpoints antes del cargador de referencias.

Este follow-up es diagnóstico sobre desarrollo históricamente expuesto. No es CV, no es una
prueba streaming y no autoriza conclusiones sobre las ocho secuencias reservadas.
