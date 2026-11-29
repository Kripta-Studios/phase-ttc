# WP4 · candidatos para una cohorte independiente

**Corte de investigación:** 2026-11-29. **Estado:** fase A terminada; fase B no
reservada. No se descargaron medios, no se abrieron etiquetas y no se creó ninguna
cuenta. `PREREGISTRATION.json` debe seguir en `planned`.

> **Actualización de atribución física (2026-11-29).** La auditoría de fuentes
> primarias concluye que los campos públicos de AV2 no resuelven el viaje/vehículo/día
> padre del UUID. nuPlan v1.1 ofrece un contrato auditable con agrupación conservadora
> `(vehicle_name, date)`, pero su inventario público empaqueta las bases en ~1,01 TiB
> para train+val y no expone el conteo fuera de los ZIP; exige cuenta/términos antes de
> descargar. Es candidato de contrato, no ruta inmediata. Véase
> [PHYSICAL_GROUPING_AUDIT_20261129.md](PHYSICAL_GROUPING_AUDIT_20261129.md). Esta
> actualización sustituye la idea de resolver AV2 mediante ciudad, pose o timestamps;
> no modifica `PREREGISTRATION.json` ni autoriza descargas.

## Decisión

**Recomiendo Argoverse 2 Sensor, condicionado a demostrar la agrupación física.**
AV2 entrega cuboides con identidad a 10 Hz y RGB sincronizado a 20 Hz. Esa cadencia
permite construir los siete estados causales `t-600,...,t` que esperan las cabezas sin
interpolar con observaciones futuras. El bucket público permite pedir una cámara y los
ficheros tabulares de cada log, en vez del log completo de aproximadamente 1 GB.

El propietario confirmó el 2026-11-28 la aceptación de los términos para investigación
no comercial. `AV2_METADATA_BUDGET.json` registra, sin descargar medios ni etiquetas,
150 UUID de `val` y un paquete selectivo presupuestado para 64 UUID:
5.892.439.826 bytes y 20.660 objetos S3. Esto resuelve acceso y presupuesto de
metadatos, no la independencia.

El equipo no puede reservar AV2 todavía porque:

1. La guía llama *vehicle log* a cada UUID de 15 s, pero no publica un identificador
   de recorrido padre, fecha de captura o jornada. Una aceptación del propietario no
   convierte esa unidad técnica en sesión física independiente. AV2 queda bloqueado
   hasta obtener una agrupación superior auditable o cambiar de conjunto. No se
   contarán 64 UUID como 64 sesiones físicas.
2. Debe comprobarse el espacio libre real en el destino antes de descargar el paquete
   selectivo presupuestado. El inventario no es una autorización de descarga.

Si el propietario rechaza cualquiera de esas dos condiciones, la alternativa es
**nuScenes agrupado por `log_token`**, no por escena. NuScenes sí define un log como
un recorrido y admite varias escenas no solapadas por log, pero exige registro e inicio
de sesión y sus cajas solo existen a 2 Hz. Esa cadencia introduce una adaptación fuerte
y reduce el valor del ensayo para una cabeza diseñada a 10 Hz.

## Comparación

| Conjunto | Acceso y licencia | Señal y verdad disponible | Unidad independiente defendible | Cadencia para PHASE-TTC | Disco frente a 31 GB | Veredicto |
|---|---|---|---|---|---|---|
| **Argoverse 2 Sensor** | Bucket S3 público; **CC BY-NC-SA 4.0**. El propietario confirmó aceptación para investigación no comercial el 2026-11-28. | Dos LiDAR de 32 haces agregados a 10 Hz; nueve cámaras a 20 Hz; poses, intrínsecos, extrínsecos y cuboides 3D con `track_uuid` a 10 Hz. | Cada UUID es un *vehicle log* de 15 s, pero no hay recorrido padre público. UUID no se trata como sesión independiente sin agrupación superior auditable. | Encaje directo: consultas y cajas a 10 Hz; para RGB se elige la última imagen `timestamp <= slot`. | Presupuesto selectivo metadata-only para 64 UUID: 5.892.439.826 bytes y 20.660 objetos; sin medios ni etiquetas descargados. Falta comprobar espacio libre real. | **Primero, condicionado.** Mejor ajuste técnico; licencia resuelta, reserva bloqueada por agrupación física. |
| **nuScenes** | Uso gratuito solo no comercial; la web exige **registro e inicio de sesión** para descargar. El propietario debe registrarse y aceptar las condiciones. | Seis cámaras a 12 Hz, LiDAR a 20 Hz, cinco radares a 13 Hz; cuboides 3D, identidad y visibilidad. Anotación en keyframes a 2 Hz. | `log` es un recorrido; una escena es un fragmento de 20 s y varias escenas pueden compartir log. Reservar `log_token` completos. | Solo dos cajas nuevas en 600 ms. Un hold causal a 10 Hz repite la caja anterior hasta 400 ms; no se permite interpolación con la caja futura. | El mini oficial ya ocupa ~4,17 GB según la comprobación previa del proyecto. No hay presupuesto público verificable del subconjunto final sin entrar en la zona de descarga; el paquete completo no cabe en `D:`. | **Alternativa científica.** Mejor agrupación, peor cadencia y acceso bloqueado por cuenta. |
| **DSEC + DSEC-Detection** | Descarga directa por secuencia, sin cuenta visible. La página oficial exige citas, pero no publica una licencia de datos inequívoca; la licencia del código no resuelve la de los datos. Pedir aclaración antes de reutilizar. | Eventos estéreo, RGB, calibración, LiDAR/IMU y disparidad; DSEC-Detection añade cajas 2D y `track_id`. No entrega cuboides 3D por objeto. | 53 secuencias seleccionadas de grabaciones crudas. Sufijos como `_a`, `_b` no deben contarse como sesiones distintas sin el ID de grabación padre. | RGB funciona a 20 Hz; los eventos son asíncronos. Para TTC habría que asociar puntos LiDAR con cajas 2D y fijar una estimación de profundidad bajo oclusión. | Eventos train: 125 GB; imágenes train: 216 GB; LiDAR+IMU: 26 GB. La descarga por secuencia cabe solo para un piloto reducido. | **Descartado para confirmación.** Tiene eventos, pero carece de verdad 3D por objeto y de una unidad física pública clara. |
| **M3ED original** | AWS/HTTPS por secuencia, sin cuenta visible; **CC BY-SA 4.0** en el sitio oficial. | Eventos estéreo, RGB/mono, LiDAR, IMU, calibración y mapas temporales entre sensores. El conjunto original no aporta cajas ni pistas de objetos. | Cada fichero es una grabación, pero varias grabaciones comparten plataforma, lugar y calibración; no hay identificador de jornada física publicado. | La sincronización permitiría entradas de eventos/RGB. Falta el objeto cuya distancia y velocidad producirían la verdad TTC. | Se puede descargar por secuencia; el sitio no ofrece un presupuesto compacto para una cohorte TTC. | **Descartado solo.** No permite TTC por objeto sin una anotación externa. |
| **Pi3DET sobre M3ED** | Repositorio y release pública en Hugging Face; la ficha del release marca MIT. Debe reconciliarse esa licencia con CC BY-SA de los medios M3ED antes de uso. | 25 secuencias, 51.545 frames y cuboides 3D a 10 Hz para vehículo/peatón. El formato público inspeccionado es de detección por frame; no documenta una identidad de pista estable como contrato. | 25 secuencias, con agrupación física sin demostrar. | La cadencia sirve, pero haría falta asociar cuboides entre frames antes de derivar velocidad. | El release público ocupa **215 GB**. No cabe y supera el alcance de WP4. | **Descartado.** Volumen, licencia compuesta e identidad temporal insuficiente. |
| **Waymo Open Perception** | Requiere **inicio de sesión y aceptación expresa** de una licencia no comercial con obligaciones sobre derivados. Solo el propietario puede avanzar. | 2.030 segmentos de 20 s a 10 Hz; cámaras, LiDAR, cajas 3D con IDs globales de pista. | La unidad pública es el segmento; la documentación consultada no ofrece recorrido padre. | Encaje directo a 10 Hz. | El conjunto completo queda fuera del presupuesto; no se investigó el catálogo tras encontrar el bloqueo de alta/licencia. | **No avanzar.** Técnicamente apto, bloqueado por alta y términos más restrictivos. |
| **Boreas-Objects-V1** | S3 anónimo, CC BY 4.0. | Cámara, LiDAR, poses y cajas 3D ~5 Hz. | Los 53 intervalos oficiales pertenecen al único ID físico `boreas-objects-v1`. | Remuestreo posible, con menos observaciones reales que la cabeza. | Selectivo, pero irrelevante al fallar independencia. | **Descartado.** Se conserva la decisión de `BOREAS_CANDIDATE.json`. |

## Fuentes primarias y hechos auditables

### Argoverse 2

- La [guía oficial del Sensor Dataset](https://github.com/argoverse/user-guide/blob/main/guide/src/datasets/sensor.md)
  declara 1.000 logs, 15 s y ~1 GB por log, 10 Hz de LiDAR, 20 Hz de nueve
  cámaras, sincronización de disparo, poses 6-DoF y calibración.
- La [página oficial AV2](https://www.argoverse.org/av2.html) declara 1 TB,
  cuboides amodales, 30 clases y CC BY-NC-SA 4.0. La anotación usa información de
  toda la pista para fijar el tamaño amodal; por eso las cajas proyectadas son una
  condición de localización de referencia, no una entrada operacional.
- El [formato oficial](https://github.com/argoverse/user-guide/blob/main/guide/src/datasets/sensor.md#annotations)
  incluye `timestamp_ns`, `track_uuid`, pose del cuboide en el marco del ego y
  `num_interior_pts`.
- Los [términos](https://github.com/argoverse/argoverse-api/blob/master/Argoverse-Terms_of_Use.txt)
  activan sus obligaciones al usar o descargar. La enumeración S3 previa del proyecto
  encontró 150 prefijos de validación, pero esta fase no volvió a consultar sus
  contenidos ni abrió `annotations.feather`.

### nuScenes

- El [tutorial oficial](https://www.nuscenes.org/tutorials/nuscenes_tutorial.html)
  define `log` como recorrido, `scene` como fragmento y cajas a 2 Hz; muestra que una
  escena referencia un `log_token`.
- El [esquema oficial](https://www.nuscenes.org/data-format) y la
  [descripción de sensores](https://www.nuscenes.org/nuscenes?tutorial=lidarseg_panoptic)
  documentan cámaras a 12 Hz, LiDAR a 20 Hz, calibración y sincronización de cámara
  con el barrido LiDAR.
- La [página de acceso](https://www.nuscenes.org/nuscenes?frame=0&sceneId=scene-0274)
  pide registro e inicio de sesión. La [FAQ oficial](https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/faqs.md)
  limita el uso gratuito a fines no comerciales.

### DSEC y M3ED

- La [descarga oficial DSEC](https://dsec.ifi.uzh.ch/dsec-datasets/download/)
  publica tamaños, ficheros individuales y 26 GB de LiDAR/IMU. El
  [formato](https://dsec.ifi.uzh.ch/data-format/) documenta eventos HDF5 a 640×480.
- El [release oficial DSEC-Detection](https://github.com/uzh-rpg/dsec-det)
  define cajas 2D con timestamp, clase y `track_id`; no define cuboides 3D.
- M3ED publica [licencia y sensores](https://m3ed.io/index.html),
  [descarga por secuencia](https://m3ed.io/download/),
  [calibración y mapas temporales](https://m3ed.io/data_overview/datafiles/) y el
  [inventario de grabaciones](https://m3ed.io/sequences/).
- El artículo primario de [Pi3DET](https://openaccess.thecvf.com/content/ICCV2025/papers/Liang_Perspective-Invariant_3D_Object_Detection_ICCV_2025_paper.pdf)
  declara 25 secuencias y anotación a 10 Hz. Su
  [release](https://huggingface.co/datasets/Pi3DET/data/tree/main) ocupa 215 GB.

### Waymo

- La [licencia oficial](https://waymo.com/open/terms/) exige iniciar sesión y aceptar
  el acuerdo no comercial.
- La [descripción oficial](https://waymo.com/open/about/) declara 2.030 segmentos de
  20 s a 10 Hz. La [especificación de percepción](https://waymo.com/open/data/perception/)
  documenta cuboides 3D y IDs globales de pista.

## Verdad TTC propuesta para el candidato

El resultado sería una **evaluación de transferencia definida por PHASE-TTC**, no un
benchmark oficial de AV2. La verdad no se construirá hasta sellar predicciones.

Para cada cuboide visible en `ring_front_center` y cada timestamp anotado `t`:

1. Transformar sus ocho esquinas al marco de la cámara con las extrínsecas del log.
2. Definir `d(t)` como la menor profundidad positiva de sus esquinas. El cero es el
   plano de la cámara, no el parachoques ni una afirmación de colisión física.
3. Estimar `d_dot(t)` mediante regresión lineal robusta sobre los siete timestamps
   `t-0.3,...,t+0.3 s` del mismo `track_uuid`. La verdad puede usar futuro porque el
   evaluador la une después del sello; ninguna entrada del modelo puede usarlo.
4. Definir `closing_speed = -d_dot` y `TTC_signed = d / closing_speed`.
   `closing_speed > 0,1 m/s` produce TTC positivo; `< -0,1 m/s`, TTC negativo;
   `|closing_speed| <= 0,1 m/s` produce `censored_near_zero_speed`, sin valor finito.
5. Excluir del primario los extremos sin la ventana completa de 0,6 s y conservarlos
   como diagnóstico. Registrar sensibilidad a ventanas de 0,4 y 0,8 s sin usarla para
   elegir el modelo.

Esta convención mide tiempo hasta el plano de referencia bajo velocidad de cierre
constante. No prueba que dos volúmenes vayan a colisionar. Un ensayo posterior puede
añadir TTC de intersección de rectángulos orientados, pero no cambiar el estimando
primario después de abrir etiquetas.

### Error temporal

AV2 anota a 10 Hz. Si se puntúa solo en sus timestamps, no existe cuantización de la
consulta; la pendiente robusta promedia 0,6 s de movimiento y puede sesgar maniobras
con aceleración. El informe debe publicar ese ancho y el residual de la regresión.

nuScenes anota a 2 Hz. Una asociación al vecino más próximo puede desplazar la verdad
hasta 0,25 s. Cerca de 0,5 s de TTC, ese límite ya equivale al 50 % del target. Para
entradas causales, nearest-neighbor está prohibido: el hold de la última caja puede
tener 0,4 s de antigüedad en la rejilla de 10 Hz. Esta es la razón técnica para no
preferir nuScenes.

## Solapamiento con pesos

Antes de reservar, el propietario de cada artefacto debe declarar conjuntos de
entrenamiento y selección. `GEO_LEARNED`, `RGB_GEO_BAND` y el Garl visual local deben
quedar congelados por SHA-256. La investigación local los sitúa en eAP/GarlTTC, no en
AV2, pero esa inferencia no sustituye una declaración de procedencia. El detector de
WP7 debe excluir AV2 de entrenamiento, preentrenamiento y selección; un detector
entrenado en AV2 invalida únicamente la condición `detector_real`, pero no autoriza a
ocultar el solapamiento.

## Acciones que corresponden al propietario

1. Obtener una agrupación física auditable superior al UUID o elegir nuScenes por
   `log_token`; no basta con decidir que UUID significa sesión.
2. Revisar el presupuesto ya inventariado y comprobar espacio libre antes de autorizar
   cualquier descarga de medios.
3. Declarar la ascendencia de los pesos y del detector de WP7.
4. Solo después, autorizar la reserva determinista y la descarga. Hasta entonces no se
   modifica `PREREGISTRATION.json`.
