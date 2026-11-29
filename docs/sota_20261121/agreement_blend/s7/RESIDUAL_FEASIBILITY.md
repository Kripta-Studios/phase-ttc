# Viabilidad del corrector residual de fase

Estado: **BLOQUEADO ANTES DE ENTRENAR O PUNTUAR**.

La intervención concreta propuesta es un único `HistGradientBoostingRegressor` con pérdida
absoluta sobre el residual de fase, entradas fijas `[phase_S7, geometry10]`, regularización y
profundidad fijadas antes de medir, y un blend residual fijo. Para cada fold exterior, el mismo
productor S7 excluido debe generar tanto las filas de meta-train como las de meta-eval; el
corrector se ajustaría sólo con targets de los otros cuatro folds. Sus gates serían:

1. IC95 superior de Δ Overall MiD `< −0,5`;
2. IC95 superior de Δ MAE `<= 0`;
3. cero fallos;
4. informar también si alcanza el gate histórico `< −3`.

No se congelan hiperparámetros ejecutables ni se inicia el experimento porque la condición de
ascendencia no puede satisfacerse con los artefactos permitidos:

- los cinco `RGB_GEO_BAND__F*__S7.npz` sólo conservan predicciones del bloque held-out;
- no conservan predicciones del meta-train hechas por ese mismo estado;
- no existen checkpoints S7 por fold; sólo existe
  `RGB_GEO_BAND__ALL__S7__M32.state.pt`, que no es un productor exterior;
- apilar OOF de folds distintos para meta-train haría que cada fila proviniera de un productor
  diferente y permitiría que targets del fold exterior influyeran en algunos productores;
- reconstruir los cinco estados exige materializar features y targets de TRAIN40, incluidas las
  ocho secuencias reservadas, expresamente prohibido en esta medición.

Una ejecución futura autorizada podría reconstruir y conservar cada estado por fold, generar
sus predicciones de train/eval antes de cualquier meta-ajuste, sellar esos artefactos y sólo
entonces congelar la receta del corrector. Hasta entonces no se le atribuye mejora ni SOTA.

