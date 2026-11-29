# Protocolo preregistrado — híbrido causal de escala consistente

Estado: **congelado antes de leer targets o puntuar**. Este trabajo es un follow-up
exploratorio subordinado al resultado primario de robustez de WP6. Aunque use
contrastes internos corregidos, no es confirmación independiente, no selecciona entre
WP6/WP3 y no abre ni sustituye WP8.

## Población y frontera de lectura

- Únicamente los 32 `development_sequence_ids` de
  `docs/sota_20261121/detector/PARTITION.json`.
- Los ocho `sealed_sequence_ids` se rechazan por identidad antes de leer columnas o
  contenido Parquet. Las lecturas de `data/train.parquet` y
  `annotations/train.parquet` deben llevar un filtro Parquet `sequence_id in dev32`.
- FCWD, Test12, `test_candidate`, `reliability_gate` y cualquier medio/label de las
  ocho secuencias reservadas quedan fuera de alcance.
- Inputs causales por consulta: `sequence_id`, `sample_token`, `track_id`,
  `timestamp_us`, `frame_timestamps_us`, `boxes_xyxy`. El target `ttc` se carga en
  una segunda lectura filtrada solo después de congelar y hashear este protocolo.

## Predictores fijados

Ventana causal: 600.000 µs. Un frame solo puede entrar si fue suministrado por una
fila del mismo track con `row_timestamp_us <= query_timestamp_us` y su timestamp está
en `[query-600000, query]`.

### DIRECT

Control aprendido directo. Usa exactamente los diez campos de
`phase_geometry.geometry.learned_inputs`: cuatro fases de expansión, número de
frames, span, clipping horizontal/vertical actual, residuo del ajuste y log-escala.
Se estandarizan con media/desviación del train-fold y se ajusta `SGDRegressor` sobre
la fase TTC con `loss=huber`, `epsilon=0.1`, `penalty=l2`, `alpha=1e-4`,
`max_iter=5000`, `tol=1e-7`, `learning_rate=adaptive`, `eta0=0.01`, `average=True`.
Cada predicción excluye por completo su secuencia.

### ROBUST_HARD

Para ancho, alto y raíz del área, se usan solo observaciones no recortadas en el eje
correspondiente. Se requieren al menos tres tiempos distintos y span >= 0,2 s. Se
ajusta `u(t)=alpha+beta*t`, `u=1/size`, inicializado por Theil-Sen y refinado por tres
iteraciones Huber IRLS (`c=1.345`, escala `1.4826*MAD + 1e-12`). La expansión es
`k=-beta/u_current`; las fases válidas de los tres ejes se combinan por mediana.
También se calculan fases pareadas para todos los lags en `[0,09,0,65]` s mediante
`k=(1-size_past/size_current)/lag`. `ROBUST_HARD` usa la fase inversa si es válida y
DIRECT en otro caso.

### HYBRID_SC

La consistencia observable, sin target, es:

`q = 0.75 * support * direction * exp(-fit_resid/0.02 - lag_disp/0.06 - axis_disp/0.06)`

donde `support=min(1,(n_frames-2)/3)`, `direction` es la fracción de estimaciones
pareadas cuyo signo coincide con la mediana, `fit_resid` es la mediana por eje de
`MAD(residuo_u)/median(abs(u))`, `lag_disp` es el MAD de fases pareadas y
`axis_disp` el MAD de fases por eje. Todo término se recorta a `[0,1]`; si el ajuste
inverso no es válido, `q=0`. La salida es
`phi_hybrid=q*phi_inverse+(1-q)*phi_direct`, recortada al soporte oficial antes de
convertir a TTC. No se aprende ni selecciona el gate.

## OOF, semillas y perturbación

- Cinco folds de secuencias, construidos para cada semilla al ordenar SHA-256 de
  `PHASE_SCALE_CONSISTENCY_V1:<seed>:<sequence_id>` y repartir round-robin.
- Semillas primarias de entrenamiento/folds: 7, 13 y 21. Se promedian las fases OOF
  por fila antes de puntuar.
- Jitter único y compartido por todos los brazos: por cada frame físico, ancho y alto
  se multiplican por `exp(N(0,0.03))`, preservando centro y recortando al sensor. El
  valor se deriva de SHA-256 de `(20261129, sequence, track, frame_timestamp, axis)`,
  por lo que una observación repetida recibe exactamente el mismo jitter. Targets
  invariantes. Los modelos se entrenan solo en clean y se aplican sin reajuste a clean
  y jitter.
- Si pasa la regla primaria, se repite todo con una semilla nueva de entrenamiento y
  folds 37, sin cambiar fórmula ni jitter ni la regla Bonferroni; su bootstrap usa
  20.000 réplicas y semilla 20261237, y exige de nuevo los cuatro límites superiores
  unilaterales 98,75 % < 0. Es una réplica de sensibilidad interna condicionada al
  éxito, no una confirmación estadística independiente.

## Métrica, contrastes y cobertura

Métrica primaria: Overall MiD oficial, con bandas y pesos oficiales. Cuatro contrastes
pareados preregistrados, siempre `HYBRID_SC - comparator` (menor es mejor):

1. DIRECT clean;
2. ROBUST_HARD clean;
3. DIRECT jitter;
4. ROBUST_HARD jitter.

Bootstrap de 20.000 réplicas de secuencias completas, semilla 20261129. Para control
FWER 0,05 se usa Bonferroni: cada contraste pasa solo si el percentil superior
unilateral 98,75 % de Δ es < 0. HYBRID_SC pasa globalmente solo si pasan los cuatro.
No se seleccionan hiperparámetros, brazos ni seeds por métricas OOF.

Todos los brazos deben emitir una predicción finita con `abs(TTC)>=0,1` para el 100 %
de las filas dev32. Un ajuste inverso inválido usa DIRECT; nunca se elimina una fila.
Cualquier fallo, cobertura inferior o MiD no finito invalida el gate. Se reportan
además FR, cobertura, MiD por banda, MAE, mediana absoluta/relativa, clipping,
validez inversa y distribución de `q`, sin claims confirmatorios secundarios.

## Regla de interpretación

El éxito autoriza únicamente la réplica/sensibilidad seed 37 y una recomendación de follow-up.
No autoriza abrir la reserva, FCWD o Test12, ni desplaza la jerarquía primaria de WP6.
