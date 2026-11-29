# Auditoría de agrupación física y alternativa a AV2

**Corte:** 2026-11-29. **Alcance:** fuentes primarias públicas y metadatos
declarados. No se descargaron datos, no se abrieron filas de cajas o etiquetas y no
se eligieron secuencias por resultados.

## Decisión

Los metadatos públicos declarados de **Argoverse 2 Sensor no permiten demostrar una
agrupación física superior al UUID del log**. El UUID identifica un log de vehículo de
aproximadamente 15 s; la documentación y la API exponen tiempo, ciudad, pose y
`track_uuid`, pero no un viaje padre, vehículo de captura ni fecha/jornada. Ciudad,
proximidad espacial o solapamiento temporal pueden detectar algunos casos cercanos,
pero no prueban que dos UUID pertenezcan a capturas físicamente independientes. El
timestamp tampoco se debe convertir en fecha sin un contrato público de época y
semántica.

Por tanto, AV2 sigue siendo técnicamente adecuado, pero **no es reservable para la
confirmación independiente por sesiones físicas** solo con esos campos. Resolverlo
exige un cruce publicado por Argoverse o una aclaración del mantenedor; no se puede
reemplazar por una heurística local.

El contrato de datos más directo para confirmar `clean_ttc_boost` es **nuPlan v1.1,
solo con los paquetes de bases de datos**, sin blobs de cámaras o LiDAR. La auditoría
de disponibilidad que sigue demuestra, sin embargo, que no es todavía una ruta de
descarga corta:

- La tabla `log` declara `vehicle_name`, `date`, timestamp Unix de inicio, nombre del
  fichero original, ubicación y token. La reserva debe agrupar conservadoramente por
  `(vehicle_name, date)`, no por escena ni por fragmento. Este grupo es auditable antes
  de abrir `lidar_box`.
- Cada `lidar_box` está ligado a un `lidar_pc` y a un `track_token`; contiene posición,
  dimensiones, orientación y velocidad en coordenadas globales. El devkit fija una
  fila cada 0,05 s (20 Hz), por lo que los siete estados causales a 10 Hz se obtienen
  por submuestreo exacto, sin interpolar con futuro.
- Para un modelo de cajas no hacen falta imágenes ni puntos. Basta la base `.db` y,
  si la transformación lo requiere, los mapas/calibración publicados. Esto evita los
  blobs de sensores, pero los ZIP de bases siguen siendo muy grandes.
- El sitio declara más de 15.000 logs en la versión completa. Aun así, el número de
  grupos `(vehicle_name, date)` **no se presume**: el primer gate debe inventariar solo
  la tabla `log` y exigir al menos 64 grupos elegibles antes de reservar. Esa consulta
  no abre cajas, tracks ni targets.

nuPlan no es verdad manual de cuboides: el proveedor declara que las cajas proceden de
un sistema de percepción offline. Es geometría de capturas reales con pistas
temporales, pero conserva sesgo de pseudoetiquetado. La confirmación deberá llamarse
**transferencia externa sobre geometría autoetiquetada**, publicar esta limitación y
derivar TTC solo después de sellar predicciones, igual que en el borrador AV2.

## Disponibilidad efectiva y tamaño

El 2026-11-29 se consultó únicamente `ListObjectsV2` del bucket oficial anónimo. El
resultado reproducible está en `NUPLAN_PUBLIC_INVENTORY_20261129.json`. No se pidió el
cuerpo de ningún ZIP ni se inspeccionó su directorio central.

- El catálogo publica nueve ZIP de entrenamiento por ciudad/parte. Suman
  **1.017.278.085.874 bytes (947,414 GiB)**.
- `train + val` suma **1.114.235.365.709 bytes (1.037,713 GiB)**. El ZIP `mini` por sí
  solo ocupa 8.550.100.030 bytes (7,963 GiB).
- Las bases individuales no aparecen como objetos S3: sus nombres y filas `log`
  están dentro de los ZIP. Por ello el inventario anónimo externo **no permite contar
  `(vehicle_name, date)`**, ni siquiera contando nombres `.db`, sin leer miembros del
  archivo.
- El Registry of Open Data permite navegar el bucket anónimamente, pero enlaza una
  licencia; el setup oficial ordena crear cuenta y aceptar los Terms of Use antes de
  descargar. No se debe interpretar la posibilidad técnica de `GET` anónimo como
  autorización del propietario.

Resultado: `vehicle_day_count = unknown`. La cifra de más de 15.000 logs no prueba 64
vehículo×día. Obtener el conteo exacto exige que el propietario acepte los términos y
autorice una descarga de metadatos, o que Motional publique un manifiesto externo con
nombre de DB/vehículo/fecha. Hasta entonces nuPlan es un **candidato de contrato**, no
una cohorte disponible bajo las restricciones actuales.

## Gate sin exposición a etiquetas

1. El propietario se registra, acepta los términos no comerciales y autoriza una
   transferencia de metadatos. Antes de bajar los ZIP completos, pedir a Motional un
   manifiesto de miembros o una vía selectiva; no se autoriza una descarga de blobs de
   sensores.
2. Un inventario metadata-only lee exclusivamente columnas de `log`, calcula
   `group_id = SHA256(vehicle_name || "\0" || date)` y publica conteos por grupo,
   ciudad y vehículo. No publica identificadores crudos si no son necesarios.
3. Si hay menos de 64 grupos, detener: no degradar silenciosamente la unidad a log o
   escena. Si hay al menos 64, reservar grupos completos de forma determinista desde
   una semilla preregistrada, sin consultar `lidar_box`, `track`, `scenario_tag` ni
   métricas.
4. Tras congelar la reserva, abrir únicamente las filas de las unidades reservadas,
   construir las entradas causales y sellar predicciones. La trayectoria futura usada
   para derivar TTC se une después del sello.
5. Exigir declaración de procedencia de `clean_ttc_boost` y de cualquier selector. Si
   nuPlan intervino en entrenamiento, preentrenamiento o selección, esta cohorte no es
   independiente.

## Alternativas de contraste

| Conjunto | Grupo físico verificable | Geometría/cadencia | Papel defendible |
|---|---|---|---|
| **nuPlan v1.1** | `(vehicle_name, date)` desde `log`; conteo no expuesto fuera de ZIP | Cuboides y pistas autoetiquetados a 20 Hz | **Candidato de contrato**, no ruta inmediata: requiere cuenta/términos y ~1,01 TiB para train+val si no se obtiene acceso selectivo. |
| **nuScenes trainval** | `log_token`; el tutorial define un log como un recorrido y el esquema añade vehículo, fecha y ubicación | Cuboides humanos en keyframes a 2 Hz | Alternativa con verdad humana, pero la cadencia no es comparable: solo dos cajas nuevas en 600 ms. |
| **KITTI Tracking train** | 21 vídeos; el raw publica nombres `date_drive` y tracklets | Tracklets 3D a 10 Hz | Piloto externo humano de al menos 12 unidades, pero no satisface el objetivo de 64 y requiere login. No debe sostener por sí solo la confirmación. |

El mini de nuScenes no basta: el tutorial oficial enumera solo ocho logs. JRDB ofrece
54 secuencias y geometría/pistas reales, pero su dominio de robot social y peatones no
es comparable al tráfico del modelo y no alcanza 64 unidades. Ninguna de estas cifras
autoriza selección por contenido o rendimiento.

## Fuentes primarias

### AV2

- La [guía oficial de AV2 Sensor](https://github.com/argoverse/user-guide/blob/main/guide/src/datasets/sensor.md)
  define cada unidad pública como un log de vehículo de unos 15 s y documenta
  timestamps, poses, calibración y `track_uuid`; no documenta viaje padre, vehículo o
  jornada.
- El [loader oficial de AV2](https://github.com/argoverse/av2-api/blob/main/src/av2/torch/data_loaders/scene_flow.py)
  indexa las muestras por `log_id` y `timestamp_ns`; no aporta una clave física
  superior.
- La [API oficial de mapas](https://github.com/argoverse/av2-api/blob/main/src/av2/map/map_api.py)
  vincula el mapa local al `log_id` y a la ciudad. Esto permite geometría global
  dentro del log, no atribución del viaje padre.

### nuPlan

- El [esquema oficial de nuPlan](https://github.com/motional/nuplan-devkit/blob/master/docs/nuplan_schema.md)
  define los campos físicos de `log`, las relaciones `scene -> log`,
  `lidar_box -> lidar_pc/track` y la geometría de los cuboides.
- El [código oficial de escenarios](https://github.com/motional/nuplan-devkit/blob/master/nuplan/planning/scenario_builder/nuplan_db/nuplan_scenario.py)
  fija `database_interval = 0.05` s; las consultas oficiales preservan timestamps y
  pistas.
- La [página oficial del dataset](https://www.nuplan.org/license/) declara 1.200 h,
  cuatro ciudades, cinco LiDAR a 20 Hz, cámaras a 10 Hz, cajas autoetiquetadas y
  descarga gratuita para uso no comercial tras registro. También enlaza su
  distribución en el Registry of Open Data on AWS.
- El [setup oficial](https://github.com/motional/nuplan-devkit/blob/master/docs/dataset_setup.md)
  separa las bases `.db` de `trainval` de los blobs de sensores, lo que permite la
  ruta metadata/box-only propuesta, pero exige cuenta y aceptación de términos.
- El [registro oficial de Open Data on AWS](https://github.com/awslabs/open-data-registry/blob/main/datasets/motional-nuplan.yaml)
  identifica el bucket público y enlaza sus términos. El inventario local conserva
  las claves y tamaños devueltos por ese bucket sin descargar los archivos.

### Contrastes

- El [esquema oficial de nuScenes](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md)
  declara vehículo, fecha, ubicación y `log_token`; el
  [tutorial oficial](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html)
  define el log como recorrido, admite varias escenas por log y documenta anotaciones
  a 2 Hz.
- La [evaluación oficial KITTI Tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)
  publica 21 vídeos de entrenamiento y tracklets 3D; la
  [página oficial Raw](https://www.cvlibs.net/datasets/kitti/raw_data.php) documenta
  capturas sincronizadas a 10 Hz, calibración y tracklets por grabación.
- La [página oficial JRDB](https://jrdb.erc.monash.edu/dataset/) declara 54
  secuencias, LiDAR/RGB y cajas 3D; su benchmark publica pistas temporales.

