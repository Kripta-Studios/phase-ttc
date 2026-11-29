# CODa · réplica externa terminal

Esta réplica terminal reutilizó exactamente los dos refits dev32, la proyección, los siete
ticks nominales, el proxy radial y todos los umbrales del piloto. No hubo ajuste, reranking,
sustitución de recorridos por resultado ni experimento posterior.

La cohorte se fijó desde metadata y nombres de miembros ZIP antes de descargar cajas. Excluye
los recorridos 0/1/2 y su jornada 20230116. Incluye 12 recorridos de 10 jornadas físicas; sólo
existían diez fechas elegibles. Para cada recorrido se escogieron por SHA-256 dos ventanas
disjuntas de 64 anchors y sus vecinos t−6/t+5. El recorrido 8 sólo ofrecía una ventana y se
reemplazó antes de abrir labels por el 9 según el fallback congelado de su misma fecha.

## Descarga y soporte

- 1.800 JSON de cajas seleccionados, más calibración, metadata y timestamps.
- 1.960 archivos y 34.407.932 bytes de payload útil; límite congelado: 250 MB.
- Cero imágenes, nubes, poses, AV2 o WP4.
- 61.036 oportunidades de instancia actual; 19.157 consultas proyectables (31,39 %).
- 17.211 referencias proxy válidas tras 368 identidades futuras ausentes, 650 velocidades
  radiales <0,1 m/s y 928 TTC fuera de |0,1–60| s.
- Los 12 recorridos y las 10 jornadas aportaron soporte. No se rellenó ningún soporte vacío.

## Resultado congelado

| Brazo | MAE fila (s) | Mean RTE fila | Median RTE fila | Macro día MAE | Macro día RTE |
|---|---:|---:|---:|---:|---:|
| Boost dev32 | 11,8596 | 0,6021 | 0,5121 | 12,1497 | 0,6077 |
| Control dev32 | 12,3004 | 0,6495 | 0,4361 | 12,5506 | 0,6528 |

- Delta macro por día de MAE: −0,4009 s, IC95 [−1,2345, +0,5125].
- Delta macro por día de mean RTE: −0,0451, IC95 [−0,0770, −0,0091].
- Regla de éxito preregistrada: **no superada**, porque el límite superior del IC de MAE no
  es menor que cero. La mejora de RTE sí replica en promedio por jornada, pero no basta para
  declarar mejora conjunta.
- La mediana RTE vuelve a ser peor para boost (0,5121 frente a 0,4361).

El diagnóstico congelado muestra que boost mejora principalmente el régimen recedente y los
|TTC| menores de 10 s o mayores de 30 s; en aproximación empeora MAE y en 10–30 s empeora
mean RTE. Estos estratos no participaron en selección ni decisión.

Todos los timestamps seleccionados fueron positivos y monótonos; no hubo intervalos mayores
de 105 ms. Se conservaron ticks nominales de 100 ms. Con sólo diez días físicos, los intervalos
cluster siguen teniendo precisión limitada. El resultado es un proxy ego-relativo de robot en
campus, no TTC oficial ni evidencia de generalización vial.
