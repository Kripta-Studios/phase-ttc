# CODa · transferencia externa descriptiva

Se ejecutó un piloto fijo sobre los recorridos públicos 0, 1 y 2 de CODa. Es un dominio de
robot móvil en campus y una referencia radial ego-relativa; no es TTC oficial, no demuestra
generalización vial y no comparte datos con WP4.

El protocolo, la cohorte, ambos checkpoints, los filtros y los pesos se congelaron antes de
extraer valores JSON. Desde los ZIP oficiales de TACC se descargaron por rangos únicamente
41,6 MB de anotaciones 3D, calibración, metadata y timestamps; no se descargaron imágenes ni
nubes de puntos. Las predicciones se sellaron antes de construir la pendiente radial futura.

## Soporte

- 2.736 anchors temporales candidatos en nueve tramos contiguos.
- 27.187 consultas de instancia con siete cuboides históricos proyectables.
- 26.367 referencias futuras válidas: 10.617 / 9.035 / 6.715 en secuencias 0 / 1 / 2.
- Las tres secuencias aportan soporte antes de calcular macro o intervalo; no se rellenó con
  cero ninguna secuencia vacía.
- Exclusiones del scoring: 167 identidades sin seis ticks futuros, 365 velocidades radiales
  por debajo de 0,1 m/s y 288 TTC proxy fuera de |0,1–60| s.

## Resultado

| Brazo | MAE (s) | Mean RTE | Median RTE | Macro RTE por secuencia |
|---|---:|---:|---:|---:|
| Boost dev32 | 7,9660 | 0,5397 | 0,4706 | 0,5477 |
| Control dev32 | 8,5394 | 0,6143 | 0,4162 | 0,6218 |

El delta macro boost−control es −0,0740, con intervalo cluster descriptivo
[−0,0870, −0,0585]. Sólo hay tres clusters completos; el intervalo no sustenta una afirmación
amplia. El candidato mejora MAE, mean RTE y macro RTE, pero empeora la mediana RTE.

La transformación OS1→cam0 fue ortonormal (error máximo <8e−9, determinante ~1) en los tres
recorridos. Cada centro proyectado quedó dentro del envolvente de sus ocho esquinas. Las
imágenes oficiales miden 1224×1024 según calibración y las cajas se mapearon al canvas fijo
1280×720 del modelo.

Se usaron ticks nominales de 100 ms. Los timestamps oficiales confirman aproximadamente 10 Hz;
la secuencia 2 contiene cuatro gaps de 0,2–0,3 s dentro de los tramos congelados. Se conservó
el protocolo nominal y se documentó esta limitación sin exclusión post hoc.
