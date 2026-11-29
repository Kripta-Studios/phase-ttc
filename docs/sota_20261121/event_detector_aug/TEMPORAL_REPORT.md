# Réplica temporal exacta del techo combinado

Segundo clip dev20 fijado previamente, sin ajuste y sin solapamiento temporal. Los brazos llaman la misma función de propuestas que el primer panel.

| Brazo | Propuestas | Localizados | TTC válido | MAE |
|---|---:|---:|---:|---:|
| combined_event_ceiling | 5120 | 194/264 | 177 | 4.512 s |
| frozen_event | 5084 | 171/264 | 156 | 4.319 s |

Soporte común 140; ganado 37, perdido 16. MAE pareado combinado/congelado 4.587/4.392 s; Δ 0.195 s (IC95 [-0.20872845898538253, 0.542913470113416]).

Coste CPU medido sobre caché: dos redes 8.036 s; tracker+cabeza 13.075 s. La extracción de rasters se registra por separado en el receipt del caché.

La cobertura localizada cambia de 64.8% a 73.5% (+23 objetos) y los TTC válidos de 156 a 177 (+21). El ΔMAE común de +0.195 s no es concluyente porque su IC95 cruza cero. La réplica describe cobertura temporal y error común; no constituye validación externa.

No se accedió a GT hasta después de sellar predicciones. Este panel sigue siendo desarrollo y no autoriza selección adicional.
