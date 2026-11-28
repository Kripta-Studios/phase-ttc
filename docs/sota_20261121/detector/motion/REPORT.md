# WP7 paso 1 · Resultado del control de movimiento local coherente

Generado desde `RESULTS.json`. TRAIN40 piloto es desarrollo expuesto; las ocho secuencias reservadas no se abrieron.

| IoU | Brazo | Propuestas | Localizadas | Cobertura | TTC GEO | TTC CS |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | motion | 1951 | 17/165 | 10.30% | 7 | 7 |
| 0.5 | pilot | 1838 | 16/165 | 9.70% | 3 | 3 |
| 0.3 | motion | 1951 | 42/165 | 25.45% | 15 | 15 |
| 0.3 | pilot | 1838 | 39/165 | 23.64% | 12 | 12 |

## Diferencias pareadas por secuencia

- IoU 0.5: 0.61 pp [IC95% -1.43, 2.98].
- IoU 0.3: 1.82 pp [IC95% -2.74, 6.43].

## Integridad

- Predicciones: `bfe66da9ec9f690ca0bec9e7cd6a19497ed638ead78e3a5c72dc9955d376fcfa`.
- Fuente ejecutada: `executed_run_motion.py.txt`, SHA-256
  `d6773b277f5b6c95e60f670041ec950dddd56b386fbe8bb3f1ac5fba232a757b`.
- Sello, protocolo, código, configuración, calendario, IDs y checkpoints se verificaron antes de cargar referencias.
- No hubo entrenamiento, GPU ni copias de medios.
