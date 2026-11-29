# Amendment · réplica temporal exacta

Este amendment se declaró después de sellar y puntuar la variante NMS, pero antes de
producir predicciones de la réplica temporal exacta. No modifica ni invalida el
prerregistro principal ni la variante NMS, que permanecen byte-exactos por separado.

La variante NMS ejecutó NMS IoU 0,6 independientemente en las dos redes y concatenó
16+16 cajas. Esto no era equivalente al `combined_event_ceiling` del primer panel: el
brazo original conservaba las primeras 16 cajas congeladas y aceptaba hasta 16 cajas del
candidato sólo si tenían IoU < 0,6 frente a todas las cajas ya aceptadas.

La réplica exacta del clip2 queda fijada así:

- usar el mismo calendario temporal ya congelado, rasters, pesos, tracker, cabeza,
  calibración, warm-up y scorer;
- llamar literalmente `_proposal_arms([], frozen_rows, candidate_rows)` tras el mismo
  filtro finito/no degenerado del productor de propuestas;
- comparar únicamente `frozen_event` y `combined_event_ceiling`;
- sellar predicciones antes de abrir referencias;
- reportar cobertura, TTC válido, MAE, soporte común y bootstrap por secuencia sin
  realizar selección posterior.

La variante NMS se conserva como análisis distinto y no se denomina réplica exacta.
