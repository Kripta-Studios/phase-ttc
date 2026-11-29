# Complementariedad RGB–eventos en dev20

Diagnóstico de techo, no una selección de modelo. Se combinaron las propuestas reales selladas del detector de eventos con las propuestas RGB congeladas, en los mismos 160 instantes y 226 objetos de referencia, con asignación bipartita one-to-one a IoU ≥ 0,5.

| Configuración | Sólo evento | Sólo RGB | Ambas | Ninguna | Unión one-to-one | Pequeños one-to-one |
|---|---:|---:|---:|---:|---:|---:|
| RGB top32 + event top32 | 41 | 18 | 128 | 39 | 187/226 (82.7%) | 49/76 |
| RGB all available 50 + event top32 | 40 | 20 | 129 | 37 | 189/226 (83.6%) | 51/76 |

`Sólo evento`, `sólo RGB`, `ambas` y `ninguna` clasifican referencias por matchability independiente. `Unión one-to-one` vuelve a resolver una única asignación conjunta, de modo que una propuesta no puede cubrir dos referencias.

Pequeño significa área de bbox ≤ 10875.000 px² (tercil inferior empírico del panel; 76 referencias). No se informa recall por clase: el helper DNF entrega id, bbox y TTC, pero no clase ground truth.

No se reentrenó ningún detector, no se ajustaron pesos/umbrales y no se hicieron selecciones con dev20. Este es sólo un techo de localización; no equivale a cobertura TTC desplegable ni modifica el resultado congelado.

## Integridad

- Propuestas de eventos: `91329cee22ca12a69999a3dcd9905a336a142f1c33e595c5c4082520b94e0aaf`
- Predicciones RGB congeladas: `77023fa6892fd6c42a11c66b357b23da69d28a69e5a0b41d7330bbd57da7eaf1`
- Calendario/tokens RGB: `1a0e10ca8d3d5ce02f7fb0d93d4f446f2f5a2b3d5ccf31a13bf595fcc1a2208d`
