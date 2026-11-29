# Cobertura 226 · diagnóstico y mejora inmediata

Panel dev20 original expuesto; no se tocó el panel temporal ni la reserva.

| Presupuesto | Localizados | Recall | Propuestas |
|---:|---:|---:|---:|
| 32 | 146/226 | 64.602% | 5120 |
| 64 | 149/226 | 65.929% | 8000 |
| all_available | 149/226 | 65.929% | 8000 |

## Atribución

`{'association_or_adapter': 0, 'top32_budget': 3, 'projection': 0, 'explicit_suppression': 0, 'truncated_detector_miss': 1, 'detector_or_beyond_top50': 76}`

## Candidato top-50

Localiza 149/226 con 8000 propuestas y 7851 falsos positivos a IoU 0,5. El presupuesto cambió explícitamente de 32 a 50.
El control tenía 5.120 propuestas y 4974 falsos positivos: el cambio añade 2880 propuestas y 2877 falsos positivos.
Rango máximo emitido: 128.784 m; coste CPU del camino candidato: 41.520 s total.
Asociación: switches 56→54 sobre 117→118 pares adyacentes.

## Recall por tamaño

| Tamaño | Objetos | Top-32 | Todas las 50 |
|---|---:|---:|---:|
| small | 76 | 30.263% | 34.211% |
| medium | 75 | 69.333% | 69.333% |
| large | 75 | 94.667% | 94.667% |

La DNF pública no contiene clase GT; no es posible un recall por clase con denominador válido. Entre los 149 matches del oráculo: `{'car': 138, 'truck': 8, 'pedestrian': 3}` por clase predicha.

- GEO_LEARNED: cobertura TTC 145→145; soporte común 141, nuevo 4, perdido 4; MAE calibrado común baseline/candidato 3.160/3.302 s; nuevo 7.748615936542443.

No hay NMS explícito en el decoder congelado; sólo top-k=50. Por ello supresión explícita atribuible es cero y lo no observado más allá de query 50 no puede separarse del detector.
