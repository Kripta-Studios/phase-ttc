# Complemento RGB SSDLite320 · desarrollo expuesto

## Resultado

Se congeló una sola regla antes de puntuar: conservar las primeras 24 emisiones del
`carry_previous` live y añadir hasta 8 detecciones no redundantes de usuarios viales
de `SSDLite320 MobileNetV3 Large COCO_V1`, con score mínimo 0,20 e IoU cruzado 0,60.
El presupuesto es como máximo 32; no se ajustó ningún parámetro tras ver resultados.

| Panel expuesto | Carry live | Carry 24 + RGB ≤8 | Común | Gana | Pierde | Neto |
|---|---:|---:|---:|---:|---:|---:|
| 226 | 191/226 | 195/226 | 185 | 10 | 6 | +4 |
| 264 | 215/264 | 235/264 | 210 | 25 | 5 | +20 |

La red RGB reduce los no localizados de 35 a 31 en 226 y de 49 a 29 en 264. Es una
mejora de cobertura descriptiva en ambos calendarios expuestos. No es una prueba
independiente ni autoriza extrapolar a Test12.

La pérdida de 6 y 5 objetos no es un fallo puramente aditivo: el presupuesto fijo
sustituye las posiciones carry 25–32 por slots RGB. Por ello el resultado mide la
regla completa de reasignación 24+8, no el techo de una unión carry32+RGB.

## Causalidad, geometría y calibración

- Cada consulta usa el último RGB cuya exposición terminó antes o en el corte de
  adquisición de eventos. Edad RGB min/mediana/p95/máxima: 226
  `80,009/98,7865/98,999/98,999 ms`; 264 `80,009/98,05/98,999/98,999 ms`.
- Los PNG decodificados son `1280×720 uint8`. Las cajas de torchvision vuelven a la
  resolución de entrada y se comparan por identidad en la convención compartida
  `xyxy` de píxeles semiabiertos de Garl/eAP; no hay reescalado o calibración espacial.
- La disponibilidad inmediata al fin de exposición es una aproximación de sensor;
  no incluye transporte, decodificación ni latencia end-to-end.
- Los scores COCO no están calibrados en eAP. El umbral 0,20 fue congelado a priori.

## Integridad y límite

Los pesos oficiales de 14.069.355 bytes (`a79551df…65d2`) se cargaron explícitamente
desde el path verificado con `weights=None`, `weights_backbone=None`, `num_classes=91`
y `load_state_dict(..., strict=True)`. CPU local, cuatro hilos, sin Runpod ni uploads.

La evaluación de localización anterior no reutiliza TTC de las emisiones carry como si
perteneciera a cajas RGB. Después de conocer esa localización se congeló un replay TTC
separado, descrito a continuación.

## Replay TTC post-localización

Los artefactos live no conservan propuestas de los ocho ticks históricos de warmup.
Por ello se ejecutaron dos trackers nuevos e independientes por secuencia, con el mismo
`ScalarCostTracker`, cabeza `GEO_LEARNED`, calibración isotónica y score de asociación
fijo 1,0, sobre exactamente los ocho ticks puntuables de ambos brazos.

| Panel | Brazo | Localizado | TTC válido | MAE calibrado (IC95 secuencia) |
|---|---|---:|---:|---:|
| 226 | carry replay | 191 | 161 | 4,716 [3,903, 5,641] |
| 226 | carry24+RGB replay | 195 | 163 | 4,312 [3,538, 5,111] |
| 264 | carry replay | 215 | 186 | 4,647 [3,463, 5,857] |
| 264 | carry24+RGB replay | 235 | 199 | 4,382 [3,303, 5,460] |

En soporte TTC común, 226 tiene `n=152`, ΔMAE candidato−carry `−0,407 s`, IC95
`[−0,986, 0,156]`; 264 tiene `n=177`, `−0,228 s`, `[−0,735, 0,281]`. Los IC cruzan
cero. La ganancia principal es soporte TTC válido neto (`+2` en 226, `+13` en 264),
no una mejora de error pareado demostrada.

Este replay se congeló a `2026-11-29T20:47:56.687779Z`, después de ver localización.
No equivale al productor live original: carece de warmup histórico y reinicia ambos
brazos con score fijo. Sus TTC sólo admiten comparación pareada interna al replay.

Los JSON de resultados omitían copiar `geo_head_sha256` aunque el productor sí lo
selló. `TTC_REPLAY_LINEAGE_226.json` y `TTC_REPLAY_LINEAGE_264.json` cierran ese
linaje en recibos separados: verifican scorer/protocolo, predicciones, sello, resultado,
calibración y que el `HeadRunner` resuelto coincide con el SHA sellado. No reescriben
predicciones ni convierten el replay post-localización en confirmación independiente.
