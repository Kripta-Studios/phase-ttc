# Diseño · boosting causal de cajas

## Intención

Medir si un regresor tabular no lineal reduce el MiD limpio frente a una cabeza aprendida de
cajas bajo información, población y exclusión idénticas. El resultado es interno a las 32
secuencias de desarrollo y no modifica el ganador RGB.

## Enfoques considerados

1. Reutilizar `GBM_REF`: rechazado porque consume `phase20`, cuyo productor histórico no tiene
   exclusión integral para este contraste.
2. Usar cachés RGB OOF: rechazado porque no existe linaje de productor compatible y libre de
   exposición para las 32 secuencias.
3. Comparar caja con caja: elegido. Un `HistGradientBoostingRegressor` aprende la mediana
   condicional de la fase oficial desde las diez variables geométricas causales. El control
   `GEO_LEARNED` se reajusta en las mismas filas train-only.

## Límites

- Cinco folds existentes por grupos, restringidos a los 32 IDs de desarrollo; cada evaluación
  excluye completamente sus secuencias.
- Etiquetas y pesos por banda se calculan sólo en las filas de entrenamiento de cada fold.
- Una receta y semilla, congeladas antes del scoring; sin selección por fold ni reserva.
- Condiciones: cajas limpias y jitter independiente de escala 5 % como secundaria.
- Métrica: Overall MiD oficial, invalids y bootstrap pareado de 10.000 secuencias completas.
- Las ocho identidades selladas no se abren ni se puntúan.

## Entregables

El runner falla si cambian protocolo, partición, fuente compacta o sets de identidades. Guarda
predicciones locales, recibo con hashes, `RESULTS.json` y un informe que declara mejora o
resultado negativo sin atribuirla a RGB.
