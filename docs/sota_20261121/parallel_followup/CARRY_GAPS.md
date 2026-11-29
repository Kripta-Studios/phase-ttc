# ¿Qué falta localizar con el arrastre de cajas?

Se compararon las 32 propuestas del emisor cronometrado con las anotaciones de los dos clips de desarrollo. El solapamiento se midió mediante intersección sobre unión (IoU). Una localización válida requiere IoU ≥ 0,5 y asignación uno a uno.

| Clip | Referencias sin localización | Mejor IoU entre 0,3 y 0,5, excluido 0,5 | Mejor IoU inferior a 0,3 |
|---|---:|---:|---:|
| 226 observaciones | 35 | 20 | 15 |
| 264 observaciones | 49 | 23 | 26 |

En ambos clips, ninguna referencia perdida tenía una caja con IoU ≥ 0,5 que se hubiera asignado a otro objeto. Las cajas cercanas al umbral delimitan las observaciones en las que merece la pena evaluar un mejor ajuste espacial. El otro grupo incluye objetos con solapamiento escaso o nulo.

En el primer clip se añadieron retrospectivamente **todas** las propuestas disponibles del detector RGB archivado a las cajas del arrastre. Incluso con ese presupuesto ampliado y emparejamiento óptimo, la cobertura de localización llegó a **200/226**, frente a **191/226** con arrastre solo. Quedaron **26** sin localizar. Este cálculo mide el techo para esos dos conjuntos concretos de cajas. Un sistema desplegable con límite de 32 propuestas necesita además un mecanismo de selección y una estimación TTC por pista.

Se verificaron los 320 emparejamientos de RGB del primer calendario, incluido el calentamiento. La exposición de cada fotograma comenzaba en el corte de adquisición de los eventos y terminaba de 1.003 a 19.992 µs después. Por ello, las 200 localizaciones describen un techo retrospectivo. Un sistema causal que responda en ese corte debe usar un fotograma anterior ya expuesto, o declarar y medir la demora adicional.

Se verificó el hash de cada archivo de emisiones y se comprobó que sus recorridos e instantes coincidían con el calendario correspondiente antes de contabilizar las referencias. Se usaron únicamente los veinte recorridos de desarrollo previamente evaluados. [Resultados](CARRY_GAPS.json)

```powershell
.venv/Scripts/python -m operational.coverage226.carry_gaps --eap E:/eAP_dataset --garl E:/GarlTTC_dataset --output docs/sota_20261121/parallel_followup/CARRY_GAPS.json
```
