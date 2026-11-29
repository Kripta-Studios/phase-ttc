# WP7 · Confirmación temporal congelada en dev20

## Estimando

Repetir en los mismos 20 recorridos de desarrollo el productor detector, las dos asociaciones y
la calibración isotónica fijada exclusivamente en piloto12, pero en un segundo clip temporal que
no comparte ningún fotograma con el primer panel dev20. Es repetición temporal interna, no una
cohorte independiente ni evidencia exterior.

## Selección label-blind congelada

Para cada ID del primer panel se enumeran, usando solo los relojes y miembros RGB públicos,
todos los clips de 16 instantes consecutivos a 100 ms. Se excluye cualquier clip que comparta
un timestamp o token RGB con el primer panel. Se prefieren candidatos cuya distancia entre el
extremo más próximo de ambos clips sea al menos 1.000.000 µs. Entre los candidatos estrictos se
elige con `numpy.random.default_rng(20261130)` en orden de ID; si no existe ninguno, se permite
un candidato no solapado y se registra la relajación. Si tampoco existe, la secuencia se excluye
con causa y no se sustituye.

Se conservan 8 instantes de historia y se puntúan 8. Calendario, tokens, candidatos disponibles,
separación real y exclusiones se persisten antes de ejecutar el detector. No se leen cajas,
objetos, TTC ni errores durante selección.

## Productor y análisis

- Mismo checkpoint MonoDGP SHA-256
  `dc0ce304ad1c8a791ef66395be85b09f22526bc11a834472dcb18ce16384e338`.
- Misma inferencia RGB label-free 640×384 FP32, top-32 y proyección.
- Misma asociación original y `PersistentCausalTracker` congelado.
- Mismas cabezas crudas `GEO_LEARNED` y `GEO_ROBUST_AUG_CS`.
- Calibración sin retoque: exactamente `detector_calibration/run/MODELS.json`, SHA-256
  `9d201f9e23fbf49cafb3bab8aa450b8f3917076022049d3357ec985ab7e0dcde`.

Primero se sellan las predicciones de asociación. Después se aplica y sella la calibración sin
referencias. Solo entonces se puntúa mediante el loader DNF exacto. Se reportan soporte real,
exclusiones, cobertura, MAE e IC95 por bootstrap de secuencias completas. El panel confirma o no
el patrón temporal; no altera retrospectivamente gates del primer panel.
