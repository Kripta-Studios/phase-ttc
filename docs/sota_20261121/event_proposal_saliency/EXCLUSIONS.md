# Intentos preservados y exclusiones

- `panel226_blind/` y `panel264_blind/`: v1 preliminar. El productor no indexó
  `boxes`, pero el archivo NPZ fuente contenía físicamente ese miembro. Sus resultados
  se preservan como `RESULTS_*_V1_PRELIMINARY.json`; no son la evidencia final de
  linaje label-free.
- `panel226_blind_v2/` y `panel264_blind_v2/`: intento intermedio excluido. Se selló
  con una versión de `PROTOCOL_V2.json` cuyo estado cronológico se corrigió después;
  por ello esos sellos ya no verifican contra los bytes actuales y no deben puntuarse.
- `panel226_lineage_reproduction/` y `panel264_lineage_reproduction/`: reproducción
  v2 admitida. Usa los caches derivados físicamente sin `boxes`, verifica receipt,
  extractor, shape, dtype y ambos relojes, y reproduce exactamente los hashes de
  predicción v1.

No se entrenaron ni generaron checkpoints o pesos nuevos en este experimento.
