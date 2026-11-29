# Alcance de acceso a etiquetas en los pilotos exteriores

En los pilotos iniciales, `_read_role_rows` seleccionó `target_ttc` al leer los tres parquets históricos y aplicó el filtro de secuencias después de concatenarlos. La primera versión de `mixed_fold.run` hizo lo mismo antes de seleccionar los tokens de cada rol. Esto materializó en memoria etiquetas de las ocho secuencias de reserva. El recuento posterior se comprobó leyendo exclusivamente la columna `sequence_id`.

| Archivo histórico | Filas totales | Filas de reserva leídas antes del filtro | Recorridos de reserva |
|---|---:|---:|---:|
| `P_ROWS.parquet` | 53.890 | 6.368 | 3 |
| `H_ROWS.parquet` | 18.422 | 8.145 | 3 |
| `V_ROWS.parquet` | 16.432 | 4.783 | 2 |
| Total | 88.744 | 19.296 | 8 |

Los selectores entregaron al ajuste los recorridos de desarrollo especificados en cada panel. El campo `sealed_or_test_rows_opened: 0` de los siguientes recibos es erróneo y queda invalidado. Las copias se conservan con sus hashes originales.

| `artifacts/dev32_outer` · archivo `RESULTS.json` | SHA-256 |
|---|---|
| `reduced_fold0_real32` | `16a71c3e740741dc160f29a0d0af284a15db00e45cf494ef52cf76688462fd68` |
| `exact_fold0_real32` | `ce1c34dd5164c2926593b961996e74f785efef966ce70116dcf993198aacb52a` |
| `exact_fold0_real32_v2` | `2e616164efb3cf63d41f747af07da560a1470a487b520bc17594323a4bccd737` |
| `complete_components_fold0_real32_v3` | `6b89a888fe8ec372a86933d445f90b93a27876a4b25f44ff80508fcb40c6668f` |

El primer pase `mixed_fold0_256` siguió la misma ruta de lectura (SHA-256 de `RESULTS.json` `1a1c68a5efba77b452b4e84585894bfef0ee3afcd570f2359c33fce63325b837`). El acceso también alcanza a los pilotos de coste que invocaron `_read_role_rows`. Además, antes de definir esta reserva prospectiva, la ruta histórica de `phase_geometry` cargó `target_phase` y las etiquetas de TRAIN40 completo para su validación cruzada. Por ambos motivos, un lector corregido puede demostrar separación entre ajuste y evaluación en una nueva corrida, pero la reserva de ocho recorridos conserva su exposición histórica. Test12 es una partición distinta y queda fuera de estos archivos.

El acceso a los tensores del teacher tiene un alcance diferente. La auditoría de esos tensores encontró 14 shards mixtos con hasta 256 filas adicionales de características o metadatos y verificó la identidad de las salidas de desarrollo. [Auditoría del teacher](../dev32_teacher/SUMMARY.json)

La primera ejecución completa `mixed_fold0_256` llegó a puntuar 256 filas antes
de detectar este acceso incidental. El lote antiguo posterior se detuvo durante
fold 1 y el intento `mixed_noleak_fold0_256` se detuvo antes de cerrar. Ninguno
forma parte del resumen final. Los cinco endpoints válidos usan las rutas
`mixed_clean_fold{0..4}_256`, pushdown por token y carga V posterior al sellado
físico y read-back de predicciones blind.
