# Blend RGB + boost geométrico · dev32

Resultado: **pasa el gate preregistrado**. El blend fijo en fase oficial, 75 % del
RGB_GEO_BAND sin modificar y 25 % del boost geométrico limpio OOF, reduce Overall MiD
de 40.6735 a 40.2065. La diferencia pareada es **−0.4670 MiD**, con IC 95 % por
bootstrap de secuencias **[−0.9169, −0.0178]**; el extremo superior queda bajo cero.

| Medida | RGB sin cambios | Blend 75/25 | Δ blend−RGB |
|---|---:|---:|---:|
| Overall MiD | 40.6735 | 40.2065 | −0.4670 |
| MAE (s) | 1.2593 | 1.4965 | +0.2373 |
| MiDc, banda crítica | 49.9004 | 48.9438 | −0.9565 |
| Fallos | 0 | 0 | 0 |
| MiD inválidos | 0 | 0 | 0 |
| Filas | 69,448 | 69,448 | 0 |

En la banda crítica, el IC 95 % pareado de ΔMiDc es **[−1.5583, −0.3157]**.
El beneficio según la métrica oficial no se traslada a MAE: ésta empeora 0.2373 s,
con IC 95 % pareado por secuencia **[+0.1928, +0.2838] s**.
Por tanto, el resultado admite una mejora estrecha de MiD en desarrollo, pero no una
afirmación de mejora general de error absoluto ni evidencia sobre las ocho secuencias
selladas.

La alineación token/secuencia/fold es exacta: los 69,448 tokens del boost proceden de
`train_inputs.npz` filtrado a dev32 preservando orden (folds 0–4), y se reindexaron por
token hacia el archivo RGB. Los hashes de ambos productores, fuente compacta,
partición, anotaciones, protocolo y predicciones están en `RESULTS.json`.

Cronología de integridad: la petición original ya decía explícitamente **blend en
fase** antes de toda ejecución. El primer runner se desvió e implementó los pesos en
TTC firmado; además, ese resultado quedó expuesto antes de corregir el código. Por
ello se conserva sólo como exploratorio y está excluido de selección, gate y claims
en `INTEGRITY_ERRATA.json`. El rerun corregido comprueba la dependencia vigente y
ejecuta exactamente la operación preregistrada originalmente, sin cambiar pesos,
filas, brazos, bootstrap ni gate.

El paquete auditable de dependencias, código y outputs corregidos está enumerado en
`PACKAGE_MANIFEST.json`, SHA-256
`8b85fd53d4e1f461fa1a8ece908775e73b05018eb579674cb71cabc501539b8c`.
