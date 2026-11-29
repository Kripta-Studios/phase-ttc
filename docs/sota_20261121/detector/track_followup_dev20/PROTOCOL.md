# WP7 · Protocolo preregistrado de réplica dev20

Preregistrado el 2026-11-29 antes de cargar cajas o TTC de referencia para este panel.

- Cohorte: los 20 IDs de desarrollo no piloto derivados por diferencia exacta de
  `PARTITION.json`; cero solapamiento con los ocho IDs sellados.
- Cuatro IDs fueron vistos por el checkpoint detector y se conservan en el estimando de
  asociación completo; por ello no se formula ninguna conclusión de generalización detectora.
- Calendario: un clip label-blind de 16 instantes por secuencia, 100 ms de paso, ocho de historia
  y ocho puntuados, semilla 20261129, según `DESIGN.md`.
- Detector, proyección top-32, asociación original, asociación persistente, cabezas TTC y
  constantes: congelados según `DESIGN.md`; no hay ajuste con referencias.
- Evidencia interrumpible: la inferencia se guarda por secuencia y solo se reanuda tras verificar
  checkpoint, productor, tokens y SHA-256 del recibo existente.
- Métricas: IoU 0,5/0,3, cobertura TTC, MAE, soporte común/nuevo/perdido, switches e IC95 por
  bootstrap de secuencias (10.000 réplicas; semilla 20261129).
- Gate primario: localización idéntica, delta de cobertura TTC positivo con límite inferior
  IC95 `>= 0`, y no inferioridad de MAE común de 0,5 s, para ambas cabezas a IoU 0,5.

La puntuación es una réplica interna sobre desarrollo TRAIN40 históricamente expuesto. No es
OOF, no es una prueba streaming y no autoriza abrir ni describir las ocho secuencias reservadas.
