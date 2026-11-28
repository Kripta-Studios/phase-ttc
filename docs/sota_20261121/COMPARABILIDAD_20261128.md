# Qué comparación sostiene cada afirmación sobre TTC

## GarlTTC Test con regiones suministradas

El archivo de puntuación del servidor para el envío `1058935` contiene 23,47238 Overall MiD, 6.762 muestras y cero fallos. La clasificación pública que el propietario archivó el 18 de noviembre muestra tres entradas y sitúa este envío primero. El historial posterior acredita también el control de solo cajas, con 27,97563 MiD. La posición pública posterior al tercer envío queda por verificar. [Puntuación del segundo envío](../sota_20261118/leaderboard/submission_1058935/RECORD.json) · [Clasificación archivada](../sota_20261118/leaderboard/LEADERBOARD_20261118_after_second_submission.json) · [Puntuación del tercer envío](../sota_20261118/leaderboard/submission_1063261/RECORD.json)

La variante de 23,47 utiliza RGB e historial de cajas proyectadas de cuboides. La comparación que permite atribuir una diferencia al productor visual requiere entregar exactamente las mismas cajas e imágenes a PHASE y a Garl, entrenar cada productor sin las secuencias exteriores y ajustar cada cabeza con predicciones interiores fuera de pliegue. El contraste primario, las cinco particiones y el margen relevante ya están fijados. Un intervalo que incluya cero dejaría sin resolver la diferencia entre productores. [Protocolo exterior congelado](matched_outer/PROTOCOL.md) · [Código y pesos de Garl-TTC](https://github.com/NAIL-HNU/Garl-TTC)

## EvTTC y estimación directa desde eventos

El benchmark oficial de EvTTC publica error relativo y tiempo por secuencia para diez secuencias. Su tabla especifica el sensor, la lente y el equipo de cómputo. Comparar con STRTTC o Image FoE requiere reproducir esas condiciones, los instantes puntuados y la definición del objetivo. Los porcentajes de error de EvTTC y el Overall MiD del test de GarlTTC son métricas diferentes. [Benchmark oficial de EvTTC](https://nail-hnu.github.io/EvTTC/competition/)

REACT explora otro régimen: procesa eventos individualmente, a campo completo, y comunica un error relativo del 9,59 % y 4,6 ms en su protocolo EvTTC. Una predicción global de TTC y una salida por cada objeto plantean exigencias de asociación diferentes cuando coinciden varios objetos. En el piloto de PHASE hubo múltiples objetivos en 45 de los 96 instantes puntuados. Para comparar estos métodos hace falta fijar la regla que convierte sus salidas en una predicción sobre el mismo objetivo. [Preprint de REACT](https://arxiv.org/abs/2609.19204) · [Auditoría de cobertura por objeto](per_object_events/LOSS_ANALYSIS.md)

## Resultado defendible para un artículo

La evidencia disponible permite estudiar hasta qué punto la historia causal de las regiones suministradas explica el rendimiento de un sistema en GarlTTC. El manuscrito puede presentar el resultado oficial, la referencia de solo cajas y la pérdida de cobertura al sustituir las regiones por un detector. Una afirmación de generalización requiere además sesiones independientes, verdad TTC documentada y predicciones selladas antes de abrir las etiquetas. [Hallazgos del proyecto](HALLAZGOS_Y_LIMITES.md) · [Protocolo de transferencia](independent_cohort/PROTOCOL.md)

## Adenda de preflight EvTTC — 28 de noviembre de 2026

**Decisión: `BLOQUEADO_PARA_REPRODUCCION_OFICIAL_EXACTA`.** No se ejecutó ni puntuó un comparador. El gate falló antes de abrir etiquetas: los datos de entrada de las diez secuencias están presentes, pero no existe localmente un paquete que una un método oficial, su adaptador EvTTC de diez secuencias, los instantes/objetivos oficiales y el agregador oficial. Ejecutar una aproximación obligaría a decidir retrospectivamente sensor, ROI, asociación de salida y agregación.

### Cobertura local comprobada

La población descargada coincide nominalmente con las diez secuencias de la [página oficial de competición](https://nail-hnu.github.io/EvTTC/competition/): ocho HDF5 de carretera y dos rosbags Slider, cada uno con su `bbox.csv`; los Slider incluyen además `calibParams.mat`. Son **434 filas no vacías** de caja, sin selección: 50, 43, 30, 46, 55, 59, 42, 40, 51 y 18, respectivamente.

| ID oficial/local | consultas | SHA-256 de `bbox.csv` |
|---|---:|---|
| `CCRs1-low` | 50 | `8c6c54a3d1d535747ed6e3312e6888cd702741dcb60712b8ef59cf4753e86cc9` |
| `CCRs1-medium` | 43 | `3fd726c1b043418091c4b91bfd3e40cea8b8b8f861b1ce1a6c8527b6f8f4d52c` |
| `CCRs1-high` | 30 | `8955f21d06133e6611a05da81b21546111e77bca135f54b9fd22e148eecaa890` |
| `CCRs2-low` | 46 | `36c35c6ee6f228915e6b6e2095a6676459a6e85fc0637f0ef9394476afcdc2cf` |
| `CCRs2-medium` | 55 | `87a07787a643c7e12cba98105f165264f63bbe05c19a68441eb63632950b4de6` |
| `CCRs2-high` | 59 | `91dfdc4542645b22b6ffbad23d1bdb6f9c38a2c7cc8924050e67e9d14edd22b4` |
| `CCRm-low` | 42 | `a128296a6e3fd2a2b70553e278cce31f3eeb6969f29cc865dd7b4c359c0ed14e` |
| `CCRm-medium` | 40 | `ab07ce3461a8a11a8d479e9403f9ab17618c1e6bd9a83c65d4ce358aad2e0a62` |
| `Slider-750` | 51 | `5412a0d3bc2760f7321e75c8fe0be1deba199e703889f0504cb21bf4456ac45f` |
| `Slider-1000` | 18 | `d017fbfe131c8c19323e9266c5096fb8394fa3251f678f46a61f204bbbc94d4b` |

No hay ningún `gt_ttc.csv` bajo la raíz descargada. La evaluación local anterior consiguió soporte de objetivo para 423/434 consultas mediante otras fuentes, pero documentó 11 ausencias en `CCRs1-medium` y discrepancias respecto al PDF del organizador en `CCRs1-low`, `CCRs1-medium` y `Slider-750`; por ello no es verdad oficial completa. No se reutilizó para esta adenda. [Informe de esa evaluación local](../evttc_submission_20261031/REPORT.md)

### Sensor, reloj, consulta y métrica

- **Sensor.** El leaderboard identifica para los métodos de eventos la pareja de lente de 16 mm y Prophesee EVKv4. El HDF5 contiene ramas `prophesee/event_cam_left|right` y `blackflys/left|right`, pero la documentación pública de formato no establece en esas etiquetas qué lado es la pareja de 16 mm. El adaptador local eligió `right` y trató las cajas como coordenadas del raster de eventos; ambas son inferencias locales, no una confirmación del organizador. [ADR del adaptador](../decisions/ADR-0043-evttc-competition-sensor-adapter.md)
- **Reloj.** Los HDF5 declaran timestamps internos sincronizados y guardan en `/base_timestamp` el desfase frente al rosbag. Los Slider son rosbags con eventos en `/capture_node/events` e imagen en `/image_raw`. El contrato local conserva el texto de timestamp y el orden de cada `bbox.csv`; no existe un recibo oficial que vincule esas 434 filas al conjunto exacto usado para la Tabla V. [Formato oficial](https://nail-hnu.github.io/EvTTC/download/data_format/)
- **Unidad de salida.** El formato oficial pide `index`, `timestamp (s)`, `ttc (s)` y `cost time (s)`: no hace falta convertir la predicción de segundos. Lo no resuelto es la unidad estadística: qué consultas entran, tratamiento de inválidos y si el porcentaje por secuencia es media por consulta, por run u otra reducción.
- **Métrica publicada.** La Tabla V publica `e_TTC (%)` por secuencia y dice que los resultados se promedian sobre múltiples ejecuciones, pero el material público inspeccionado no entrega el scorer ejecutable ni su contrato completo. El `Overall MiD` de GarlTTC y el `e_TTC` de EvTTC no son intercambiables. [Artículo EvTTC, sección VI y Tabla V](https://arxiv.org/html/2412.05053v3#S6)

### Herramientas primarias y ejecutabilidad actual

| Método/repositorio primario | Lo que está publicado | Por qué no es ahora el comparador exacto de diez secuencias |
|---|---|---|
| [STRTTC](https://github.com/NAIL-HNU/event_aided_ttc) | MATLAB R2022a y runner para `FCWD` | No publica un runner EvTTC; MATLAB no está instalado localmente. Adaptarlo fijaría retrospectivamente consultas y sensor. |
| [ETTCM](https://github.com/neuromorphic-paris/ETTCM) | C++ probado en Ubuntu 20.04 y secuencias propias | No hay clon local ni adaptador EvTTC de diez secuencias; el host tampoco tiene CMake disponible. |
| [FAITH](https://github.com/tudelft/faith) | Funciones MATLAB sobre flujo y paquetes ROS 1 para DVS240 | No acepta directamente EVK4 HDF5/Slider ni produce el contrato de una predicción TTC por cada fila oficial. |
| CMax, AEB-Tracker e Image's FoE | La página enlaza los artículos | No enlaza código reproducible para su configuración EvTTC. |
| [Garl-TTC](https://github.com/NAIL-HNU/Garl-TTC), commit local `256661242b8a7f5e56aa3c1c02348b30f6e89de6` | Inferencia/evaluación para eAP/GarlTTC y CodaBench | Su runner oficial usa otro dataset, tokens y métrica; no contiene referencias a `EvTTC`, `CCRs1` o `Slider-750`. La comparación EvTTC publicada por Garl abarca solo tres secuencias, no estas diez. |

Existe un run histórico local en `output/garl_evttc_competition_20261028`: 1.302 registros (434×3 variantes), `query_manifest_sha256=56eb6f063c0865a5b3953f5ce1084170912996bf7b671cdc1862ff2a632d6f3e`. Su propio `summary.json` es `PARTIAL`, marca `official_accuracy_evaluated=false`, y el freeze declara `targets_read=false`; además fue una adaptación ejecutada en CUDA. No constituye un comparador oficial, no se reejecutó en CPU y sus artefactos sellados no se modificaron.

### Condición mínima para desbloquear

Hace falta un paquete o confirmación primaria que fije conjuntamente: (1) correspondencia 8/16 mm con `left/right`; (2) identidad y reloj de cada consulta; (3) targets oficiales de las 434 consultas o scorer ciego oficial; (4) fórmula, inválidos y agregación de `e_TTC`; y (5) adaptador/configuración del método elegido. Hasta entonces solo pueden citarse las cifras publicadas por EvTTC como referencia externa, sin recalcularlas, mezclarlas con MiD ni inferir un ranking nuevo.
