# Variante temporal NMS 16+16

Resultado preservado, pero no es la réplica exacta del brazo combinado principal: aplica
NMS separada por red. Segundo clip dev20 fijado previamente, sin ajuste y sin
solapamiento temporal.

| Brazo | Propuestas | Localizados | TTC válido | MAE |
|---|---:|---:|---:|---:|
| combined16_16_nms | 5120 | 195/264 | 184 | 4.351 s |
| frozen32_nms | 5033 | 171/264 | 157 | 4.152 s |

Soporte común 145; ganado 39, perdido 12. MAE pareado combinado/congelado 4.269/4.117 s; Δ 0.151 s (IC95 [-0.26960776751794807, 0.6073362273330614]).

Coste CPU medido sobre caché: dos redes 3.914 s; tracker+cabeza 8.578 s. La extracción de rasters se registra por separado en el receipt del caché.

La cobertura localizada sube de 64,8% a 73,9% (+24 objetos) y los TTC válidos de 157 a 184 (+27). El ΔMAE común de +0,151 s no es concluyente porque su IC95 cruza cero. La ganancia de cobertura 16+16 se replica temporalmente, pero no demuestra mejora de error ni validación externa.

No se accedió a GT hasta después de sellar predicciones. Este panel sigue siendo desarrollo y no autoriza selección adicional.
