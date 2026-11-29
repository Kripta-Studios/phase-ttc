# Anexo · Contraste conjunto de sistema en dev20

Contraste descriptivo post-hoc a IoU 0,5: asociación original con cabeza cruda frente a asociación persistente con calibración isotónica fijada solo en piloto12. No modifica el veredicto raw preregistrado.

| Cabeza | Cobertura antigua | Cobertura persistente+calibrada | ΔMAE común (IC95) | MAE nuevos (IC95) | MAE total calibrada (IC95) |
|---|---:|---:|---:|---:|---:|
| GEO_LEARNED | 34/226 | 145/226 | -1.9729 [-6.8815, 1.9386] (n=34) | 3.0015 [2.2189, 3.9121] (n=111) | 3.2140 [2.2707, 4.2831] (n=145) |
| GEO_ROBUST_AUG_CS | 34/226 | 145/226 | -1.8595 [-6.2164, 1.3889] (n=34) | 2.7994 [1.9580, 3.8082] (n=111) | 3.0305 [2.0514, 4.1012] (n=145) |

Los intervalos remuestrean las 20 secuencias completas (10.000 réplicas, semilla 20261129). En los 111 objetos nuevos no existe error pareado del sistema antiguo porque no emitió TTC; por eso se informa su MAE calibrado por separado.
