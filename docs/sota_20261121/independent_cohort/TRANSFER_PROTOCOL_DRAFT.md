# WP4 · borrador de protocolo de transferencia AV2

**Estado:** `draft_blocked_physical_grouping_and_freeze`. Este fichero no es una prerregistración,
no contiene sesiones reservadas y no debe recibir un hash de congelación. Concreta lo
que puede fijarse sin enumerar otra vez el bucket, descargar medios ni abrir etiquetas.

El protocolo vigente sigue siendo [`PROTOCOL.md`](PROTOCOL.md). Cuando se resuelvan
los bloqueos, el orquestador copiará este contenido a un fichero versionado, rellenará
los campos pendientes, calculará SHA-256 y actualizará `PREREGISTRATION.json` en una
misma operación auditada.

## 1. Condiciones de activación

El propietario confirmó el **2026-11-28** la aceptación de los términos de AV2 para
investigación no comercial. Esa condición queda registrada, pero no convierte un UUID
de log en una sesión física independiente.

Las condiciones restantes deben constar por escrito:

- una fuente externa y auditable aporta una agrupación por recorrido físico superior,
  o el diseño cambia de conjunto; una simple aceptación no demuestra independencia;
- se comprueba en el destino que el paquete selectivo presupuestado deja espacio libre
  suficiente durante descarga y extracción;
- ningún modelo ni detector evaluado se entrenó, preentrenó o seleccionó con los logs
  reservados;
- WP7 entrega detector y tracker congelados o se declara que `detector_real` queda
  pendiente sin sustituirlo por cajas anotadas.

Si falla una condición, el estado continúa `planned`.

## 2. Reserva, sin mirar contenido

**Universo:** UUID de logs del split público `val` de AV2 Sensor. No se usarán `train`
ni `test`. El catálogo puede enumerarse, pero no se abrirán imágenes,
`annotations.feather`, LiDAR ni poses durante la selección.

**Exclusiones previas:** logs presentes en cualquier conjunto usado por pesos
congelados; logs sin los nombres de fichero exigidos según el catálogo; grupos físicos
que el propietario identifique como solapados. No se excluye por ciudad, clase,
movimiento, clima, número de objetos ni tamaño de fichero.

**Estado del presupuesto sin reserva:** `AV2_METADATA_BUDGET.json` registra 150 UUID
de `val` y un paquete selectivo presupuestado para 64 UUID: 5.892.439.826 bytes y
20.660 objetos S3. No se descargaron medios ni etiquetas. Es un presupuesto de disco,
no una selección confirmatoria ni 64 sesiones independientes.

**Orden determinista, bloqueado:** solo cuando exista `independence_group_id` con
procedencia auditable se ordenará ascendentemente por
`SHA256("phase-ttc-av2-independent-v1\0" + independence_group_id)` y se seleccionarán
los primeros 64 grupos. No se sustituye `independence_group_id` por `log_uuid`. Si hay
menos de 64 grupos, se para y revisa el diseño sin mirar etiquetas. El suelo de 12 solo
autoriza un piloto de ingeniería con precisión oculta, no una conclusión confirmatoria.

El manifiesto congelado contendrá `log_uuid`, `independence_group_id`, split, claves
S3, tamaños, ETag, licencia, cámara, versión del esquema y el hash del propio
manifiesto. La lista concreta permanece pendiente de una agrupación física auditable.

## 3. Paquete por log

Descargar solo:

- imágenes de `ring_front_center`;
- intrínsecos y extrínsecos;
- poses del ego;
- `annotations.feather` y mapa de timestamps;
- metadatos necesarios para verificar versión e integridad.

No descargar las otras ocho cámaras ni los barridos LiDAR. Los cuboides ya forman una
pista 3D derivada de LiDAR; el evaluador no necesita volver a procesar puntos crudos
para el estimando fijado. Si una auditoría posterior exige LiDAR, será otro protocolo.

## 4. Población congelada

### Consultas

Cada timestamp de anotación a 10 Hz después de 600 ms de historia en el mismo log es
una oferta. La consulta conserva `offered`, aunque ningún método pueda responder.

### Objetos

Clases móviles del esquema AV2 que representen vehículo, peatón, ciclista o
motociclista. La tabla exacta de categorías se copiará del esquema, sin contar
instancias. Un objeto es elegible si:

- mantiene el mismo `track_uuid` en los siete slots causales;
- el cuboide proyecta un rectángulo de área positiva en `ring_front_center`;
- **las ocho esquinas** tienen profundidad de cámara
  `z > near_plane_epsilon_m`, con `near_plane_epsilon_m = 0,05 m`;
- la proyección no requiere clipping contra el plano cercano: cualquier cuboide con
  una esquina `z <= 0,05 m`, que cruce el plano o active clipping 3D real se marca
  `truth_ineligible`. El recorte contra el borde de imagen es distinto y se conserva
  para los estratos de truncado y saturación;
- existe la ventana centrada de verdad de ±0,3 s;
- la profundidad y la pendiente son finitas.

No se filtra por magnitud de error, TTC derivado, dificultad o éxito del detector.

### Estratos informados

- `approach`: `closing_speed > 0,1 m/s`;
- `recede`: `closing_speed < -0,1 m/s`;
- `near_zero_speed`: valor absoluto menor o igual que 0,1 m/s, censurado;
- `truncated`: la proyección amodal cruza el borde de imagen;
- `not_truncated`;
- `saturated`: la proyección amodal toca al menos tres bordes o su intersección
  visible cubre más del 60 % del encuadre; `not_saturated` en otro caso;
- `occlusion=occluded`: al menos el 30 % del rectángulo amodal queda cubierto por
  proyecciones de cuboides válidos más cercanos; `not_occluded` en otro caso y
  `unknown` si no puede calcularse. El umbral y la rasterización se congelan con el
  evaluador;
- `low_lidar_support`: `num_interior_pts` por debajo del umbral congelado;
- `normal_lidar_support`.

AV2 no publica un campo de oclusión equivalente al `visibility_token` de nuScenes.
Por eso el campo `occlusion` se rotula siempre como **proxy geométrico**, no como verdad
de visibilidad. `low_lidar_support` sigue siendo un proxy separado y nunca se renombra
«oclusión». El informe publica ambos y el estrato de saturación sin combinarlos tras
ver resultados.

## 5. Tres modos de entrada

### `supplied_immediate`

Proyectar las ocho esquinas del cuboide amodal con la calibración del log, tomar su
envolvente 2D y recortar solo al construir el crop. Cada tabla llevará la leyenda
«entrada procedente de anotación 3D, con tamaño amodal ajustado usando la pista
completa». Esta condición mide la cabeza TTC con localización de referencia; no mide
una cadena desplegable.

### `supplied_delayed_50ms`

Usa exactamente la misma caja que `supplied_immediate`, pero su
`effective_available_us` es `capture_us + 50.000`. Las cajas aún no disponibles al
tiempo de consulta no entran en la historia. Este control mide el coste causal de
50 ms sin cambiar localización, asociación ni verdad.

### `detector_real`

El detector recibe solo imágenes cuyo timestamp no supera la consulta. El tracker usa
solo detecciones con `available_us <= query_us`. Se registran detección perdida, cambio
de ID, oclusión declarada por el tracker, truncado, latencia y antigüedad de cada caja.
El evaluador no reasocia una pista usando verdad después del sello. La política de
emparejamiento para puntuar se congela como parte del evaluador.

## 6. Adaptación causal a 10 Hz

Para una consulta `t`, los slots son exactamente
`t-600, t-500, ..., t-100, t` ms.

- **Cajas de referencia:** usar la anotación del mismo `track_uuid` con timestamp
  exacto. Una desviación de timestamp superior a 5 ms invalida el slot; no se interpola.
- **RGB de referencia:** en cada slot usar la última imagen de `ring_front_center` con
  `image_timestamp <= slot_timestamp`. Registrar su edad. No usar el frame posterior.
- **Detector:** seleccionar la última salida de la pista con
  `capture_us <= slot_timestamp` y `available_us <= query_us`. Registrar edad de captura
  y retraso de disponibilidad.
- **Historia incompleta:** conservar la oferta y emitir `insufficient_history`; no
  rellenar con la primera caja ni con verdad futura.
- **Garl visual:** extraer de esta misma serie los endpoints causales que exige su
  contrato nativo. No darle una caja distinta ni un intervalo privilegiado.

Las predicciones se producen antes de construir `TTC_signed`.

## 7. Verdad sellada

En el evaluador ciego:

1. transformar las esquinas del cuboide a `ring_front_center`;
2. calcular `d(t)`, mínima profundidad positiva;
3. ajustar una recta robusta a `d` en `t±0,3 s` dentro del mismo `track_uuid`;
4. calcular `closing_speed=-d_dot`;
5. emitir `TTC_signed=d/closing_speed` si `|closing_speed|>0,1 m/s`; en caso contrario,
   emitir censura.

Se guarda el residual de la recta, número de puntos y sensibilidad descriptiva a
ventanas de 0,4 y 0,8 s. La sensibilidad no selecciona modelo. La referencia es el
plano de cámara y supone velocidad de cierre constante; no se denominará tiempo de
colisión física.

## 8. Modelos y huellas pendientes

Antes de descargar medios se rellenan:

| Artefacto | SHA-256 | Ascendencia de datos | Estado |
|---|---|---|---|
| `GEO_LEARNED` | pendiente | eAP/TRAIN40, por certificar | no congelado |
| `RGB_GEO_BAND` | pendiente | eAP/TRAIN40, por certificar | no congelado |
| Garl-TTC visual | pendiente | por certificar | no congelado |
| detector WP7 | pendiente | debe excluir AV2 reservado | no disponible |
| tracker/asociación | pendiente | configuración y código | no disponible |
| evaluador | pendiente | código y dependencias | no congelado |
| política de retrasos | pendiente | JSON/YAML canónico | no congelado |

No se sustituye una huella pendiente con el nombre de un método.

## 9. Sellado y evaluación

La ruta confirmatoria es
`operational.independent_cohort.evaluator.score_sealed_confirmatory`, con esquema de
salida `phase_ttc_independent_results_v2` y `scope=confirmatory_session_macro_rte`.
`score_sealed` v1 se conserva solo por compatibilidad con recibos de desarrollo.

1. Antes de predecir, producir un recibo canónico
   `phase_ttc_confirmatory_freeze_v1`, con estado `APPROVED`, que contenga el SHA-256
   del manifest aprobado —calculado fuera del sello de predicciones—, la lista no
   vacía de modelos esperados y las huellas de detector, tracker/asociación, política
   temporal y evaluador. El sello debe enlazar el SHA-256 canónico de este recibo.
   `score_sealed_confirmatory` exige el recibo esperado, lo valida contra el sello y
   rechaza cualquier alteración o dependencia ausente.
2. Verificar hashes de medios y artefactos.
3. Ejecutar los tres modos (`supplied_immediate`, `supplied_delayed_50ms`,
   `detector_real`) en todas las ofertas y guardar fallos explícitos.
   Cada fila contiene exactamente una predicción o un fallo con motivo no vacío.
4. Crear `predictions.seal.json` con hashes por fragmento y hash raíz.
5. Un proceso distinto, sin acceso a pesos ni configuración de ajuste, construye los
   bytes de verdad v2, verifica el sello y registra el SHA-256 calculado sobre esos
   bytes reales; la ruta confirmatoria no acepta una huella declarada por el llamador.
6. Calcular una sola vez RTE macro por sesión y remuestrear sesiones completas. La
   cobertura operacional usa todas las ofertas elegibles y no depende de TTC finito.
   La regresión usa solo `regression_eligible`; `censored_near_zero_speed` y
   `truth_ineligible` se cuentan aparte. El error primario usa soporte común de
   regresión entre los tres modos. La salida reconcilia `offered` en una tabla cruzada
   de elegibilidad operacional por estado de verdad; ambas marginales deben sumar el
   mismo denominador o la evaluación falla.
7. Aplicar la regla vigente: margen práctico de 3 puntos de RTE y objetivo de
   semianchura 2 puntos. Informar aproximación y alejamiento por separado.

Cualquier cambio posterior a la apertura convierte el resultado en desarrollo y exige
otra cohorte.

## 10. Bloqueos antes de congelar

- agrupación física auditable superior al UUID; los términos ya fueron aceptados pero
  no resuelven esta condición;
- comprobación de espacio libre para el presupuesto ya inventariado
  (5.892.439.826 bytes para 64 UUID; sin medios ni etiquetas descargados);
- congelación del proxy geométrico de oclusión y de la regla de saturación;
- tabla de categorías móviles;
- detector/tracker de WP7 y su ascendencia;
- hashes de los tres modelos, evaluador y política temporal.

Mientras quede un bloqueo, no se generan IDs reservados ni se modifica
`PREREGISTRATION.json`.
