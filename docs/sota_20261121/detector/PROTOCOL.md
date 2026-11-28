# WP7 paso 0 · Partición fijada antes de entrenar el detector

Estado: **congelado antes de cualquier entrenamiento o evaluación del detector**.  
Identidad: `PHASE_TTC_WP7_PARTITION_V1_20261128`.

## Pregunta y alcance

Este paso fija qué secuencias de eAP TRAIN40 se pueden usar para desarrollar el detector y
cuáles quedan reservadas para la única evaluación interna de WP8. No entrena modelos, no
calcula métricas y no inspecciona medios, eventos, regiones, identidades de objeto ni TTC.

El bloque reservado es un *holdout* interno. TRAIN40 ya se ha usado extensamente para
desarrollar PHASE-TTC y doce de sus secuencias participaron en el piloto sin cajas. Reservar
ahora ocho IDs reduce la adaptación futura a esas secuencias, pero **no crea una cohorte nueva
ni evidencia de generalización externa**. Otros experimentos denominados independientes o
fuera de pliegue tampoco cambian este alcance: la población fuente sigue siendo TRAIN40
históricamente expuesta.

## Única información admitida

La construcción usa exclusivamente:

1. los 40 `sequence_id` ya congelados en
   `docs/sota_20261121/matched_outer/PROTOCOL.json`, SHA-256
   `c5a6260e033760909834dcc32ffe3bbefda480087c640f4fc8198c1785a76508`;
2. los 12 `sequence_id` del calendario ya sellado del piloto de
   `docs/sota_20261121/per_object_events/predictions.json`, SHA-256
   `bb319566a37e04d78a918729eeb2bd97091ccefda914c72749b4ff62ae0ef5d8`.

No se usa ningún atributo del contenido, escenario, número de objetos, duración, target,
imagen o stream. La implementación no importa librerías de acceso a datos.

## Regla de partición, fijada

1. Validar unicidad de los 40 IDs y que los doce IDs del piloto pertenezcan al universo.
2. Incluir obligatoriamente las doce secuencias del piloto en desarrollo.
3. Para cada uno de los 28 IDs restantes, calcular
   `SHA256(namespace + NUL + sequence_id)`, donde el namespace es
   `PHASE_TTC_WP7_PARTITION_V1_20261128:sealed-rank`.
4. Ordenar por la huella hexadecimal y usar el ID como desempate.
5. Reservar los primeros ocho; los otros veinte, junto con las doce del piloto, forman las
   32 secuencias de desarrollo.

El resultado completo y las huellas están en [PARTITION.json](PARTITION.json). La regla es
invariante al orden de entrada y falla ante duplicados, IDs del piloto desconocidos o tamaños
imposibles.

## Uso permitido

### Desarrollo: 32 secuencias

- Crear dentro de estas 32 secuencias los pliegues necesarios para obtener detecciones fuera
  de pliegue.
- Ajustar arquitectura, representación, seguimiento y criterios de paso usando solo esos
  pliegues.
- Mantener registro por checkpoint de todas las secuencias vistas.
- Las doce secuencias del piloto son desarrollo histórico expuesto y nunca se describirán
  como validación nueva.

### Bloque reservado: 8 secuencias

- WP7 no abre imágenes, eventos, anotaciones, targets ni estadísticas descriptivas de estos
  IDs.
- No se materializan representaciones, no se ejecuta inferencia y no se consulta siquiera la
  disponibilidad de instantes anotados.
- Solo WP8 puede abrirlo, una vez congelados por huella detector, seguidor, cabeza TTC,
  normalización, presupuesto de regiones, código y regla de puntuación.
- Tras abrirlo queda consumido. No se vuelve a entrenar, seleccionar o calibrar con su
  resultado.

## Evaluación ya fijada para WP7/WP8

La población futura son todos los instantes anotados de cada secuencia, no los ocho instantes
del piloto. La evaluación contará todos los objetos de referencia, incluso si no reciben
salida, y usará:

- cobertura de localización a IoU 0,5 y 0,3;
- precisión con un máximo de 32 regiones por instante;
- emparejamiento uno a uno por IoU, sin consultar TTC;
- cambios de identidad y fracción de pista seguida;
- fracción con 600 ms de historia suficiente para TTC;
- latencia por instante desde disponibilidad del sensor;
- intervalos mediante remuestreo de secuencias completas.

Una propuesta sin pareja puede corresponder a un objeto real sin anotación TTC; por ello la
precisión frente a esas anotaciones es una cota inferior. El detector que produzca resultados
para una secuencia de desarrollo no puede haber visto esa secuencia durante ajuste.

El bloque reservado solo se abre si el detector supera al control clásico en cobertura IoU
0,5 con intervalo por secuencias que excluya cero y alcanza al menos 50 % de cobertura fuera
de pliegue, o el umbral de utilidad que fije WP6 sin consultar el bloque reservado.

## Reproducción y verificación

Desde la raíz del repositorio:

```powershell
.\.venv\Scripts\python.exe -m operational.detector.partition `
  --output docs/sota_20261121/detector/PARTITION.regenerated.json
.\.venv\Scripts\python.exe -m pytest tests/unit/test_detector_partition.py -q
```

La regeneración debe ser JSON-equivalente a `PARTITION.json` y conservar su
`manifest_sha256`. La prueba comprueba determinismo, disjunción, exhaustividad, tamaños,
inclusión de las doce secuencias del piloto, validación del manifest y ausencia de dependencias
de datasets o medios en el constructor.

La prueba también extrae exclusivamente los campos de identidad archivados
`outer_design.fold_0..fold_4` y las claves de `schedule`, y exige igualdad exacta con las
listas embebidas. Cualquier cambio de bytes en esas fuentes requiere una nueva identidad de
protocolo; no se sustituuyen silenciosamente las huellas.
