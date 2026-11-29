# Exclusiones

- `artifacts/sota_20261121/event_proposal_ssdlite/panel226_blind/` es un intento
  técnico no autoritativo. Aunque verificó el SHA del archivo oficial, el constructor
  con enum resolvía los pesos mediante Torch Hub en vez de cargar explícitamente el
  path verificado. No se puntuó y queda excluido.
- `panel226_blind_explicit_weights/` y `panel264_blind_explicit_weights/` son los
  únicos productores admitidos. Sus sellos enlazan protocolo, runner, regla, pesos,
  media, calendario y carry antes de abrir referencias.

No existen variantes de umbral/fusión ni checkpoints entrenados. El ensayo primario
de localización no emite TTC. El replay TTC posterior
usa `ttc_replay226_blind/` y `ttc_replay264_blind/`; no entrena pesos, no cambia la
fusión y está explícitamente separado del live por ausencia de warmup histórico.
