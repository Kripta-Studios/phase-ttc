# Propuestas causales de saliencia · desarrollo expuesto

## Resultado

El brazo v1 se selló antes de abrir referencias: 24 emisiones del carry live y hasta
8 componentes de actividad causal del raster, presupuesto máximo 32. No usa cajas
de referencia para producir, ordenar ni dimensionar propuestas.

Los NPZ históricos v1 contenían un miembro `boxes` aunque el productor sólo indexó
`images` y `times`. La reproducción v2 elimina físicamente ese miembro, conserva
únicamente `images/times/ends`, exige recibo y contrato de raster y reproduce bytes
de predicción idénticos en ambos paneles. V2 ocurrió después de conocer los resultados
v1: endurece linaje, no es una confirmación preregistrada nueva. Los resultados JSON
sin sufijo corresponden a v2; los v1 se preservan como `*_V1_PRELIMINARY.json`.

| Panel | Carry live | Saliencia 24+8 | Común | Gana | Pierde | Sin localizar candidato |
|---|---:|---:|---:|---:|---:|---:|
| 226 | 191/226 | 190/226 | 184 | 6 | 7 | 36 |
| 264 | 215/264 | 210/264 | 210 | 0 | 5 | 54 |

La nueva fuente sí alcanza 6 de los 35 objetos que el carry no localizaba en el
panel primario, pero sacrifica 7 localizaciones: el saldo es −1. En el calendario
temporal expuesto secundario no añade ninguna y pierde 5. Por tanto, el resultado **no promueve**
esta mezcla ni justifica sustituir el carry. Localiza una complementariedad débil en
226 que no se replica en el desarrollo 264; un generador futuro necesitará una regla de asignación
de presupuesto mejor que el corte fijo 24+8.

La comparación TTC sobre soporte común se conserva por separado. Las propuestas de
saliencia nuevas no tienen cabeza TTC; únicamente las emisiones carry retenidas
pueden contribuir a ese diagnóstico. En 226 hay 174 TTC comunes: ΔMAE candidato−carry
`−0,028 s`, IC95 por secuencia `[−0,085, 0,000]`; en 264 hay 202: `−0,031 s`,
`[−0,084, 0,003]`. El cambio de asignación y la pérdida de soporte impiden interpretar
estas pequeñas diferencias como mejora end-to-end; no cambian la conclusión de cobertura.

## Límite de afirmación

Desarrollo train/dev ya expuesto. Sin Test12, reservas, cloud, Runpod, uploads ni
ajuste de parámetros después de puntuar. Los hashes de protocolo, productor, inputs,
predicciones y sellos están en los JSON de resultados.

Los literales `frozen_at_utc` de ambos protocolos fueron introducidos manualmente y
no son horas válidas. Se preservan porque los sellos los enlazan; `TIMESTAMP_ERRATA.json`
registra las horas de modificación observadas y limita su interpretación a ordenación.
