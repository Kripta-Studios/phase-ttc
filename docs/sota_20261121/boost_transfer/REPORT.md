# Transferencia FCWD del boosting limpio de cajas

La interfaz geométrica es compatible: FCWD produce los mismos diez campos `G_FIELDS`, en el
mismo orden, que el contrato de inferencia del refit dev32. Existe una diferencia de dominio
documentada: la consulta FCWD usa 625 ms y el ajuste dev32 limita el historial a 600 ms.

El preregistro se congeló antes de abrir `gt_ttc.csv`. Un primer intento label-free abortó al
contar 630 anchors: el valor 597 correspondía a consultas elegibles, no al total del cohorte.
La enmienda 001 dejó constancia antes del sellado y antes del scoring. Las 630 predicciones se
sellaron; 597 fueron elegibles tras interpolar targets.

| Brazo | Macro RTE | Micro RTE | Mediana RTE | MAE (s) |
|---|---:|---:|---:|---:|
| Boost candidato | 0.2580 | 0.2577 | 0.1248 | 1.6721 |
| Control aprendido | 0.2859 | 0.2863 | 0.1184 | 2.0531 |

El delta macro candidato−control fue −0.0279. Por secuencia fue −0.1510, +0.0254 y +0.0421:
la ventaja agregada no es uniforme. FCWD está expuesto en desarrollo y sólo contiene tres
secuencias; este resultado es descriptivo y no demuestra generalización independiente.
