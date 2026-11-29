# Protocolo de latencia online del híbrido 24+8

## Pregunta

¿Cuánto tarda, en la RTX 5070 Ti Laptop local y con lote uno, una emisión real
del híbrido congelado que combina las 24 propuestas RGB mejor puntuadas de
MonoDGP con hasta ocho propuestas nuevas del detector de eventos cuyo IoU es
menor que 0,6 respecto a las ya seleccionadas?

## Población y congelación

El piloto usa la primera secuencia (`2Y46OkK3ff`) del calendario dev20
congelado asociado al panel de 226 objetos. Ejecuta los 16 instantes en orden:
ocho calientan modelos, grafo y tracker, y los ocho restantes se miden. No abre
las referencias de objetos, etiquetas TTC, Test12 ni datos reservados. El
checkpoint MonoDGP, los pesos del detector de eventos, la regla 24+8, el
tracker, la cabeza `GEO_LEARNED` y su calibración son los del análisis
congelado. El piloto no reestima precisión ni cobertura.

## Productor y reloj

En cada tick el mismo proceso persistente realiza:

1. lectura/decodificación RGB y lectura causal de 40 ms de eventos;
2. preprocesado RGB, copia a GPU y forward MonoDGP;
3. decodificación y proyección de cuboides al plano de eventos;
4. ráster nativo, grafo CUDA y top-32 del detector de eventos;
5. fusión top-24 RGB + hasta ocho eventos con IoU < 0,6;
6. asociación persistente, cabeza geométrica calibrada y serialización JSON.

Se conservan dos observaciones de reloj por tick:

- `inputs_ready_to_emission_ms`: desde RGB decodificado y paquete causal de
  eventos en RAM hasta terminar los bytes JSON;
- `archive_to_emission_ms`: además incluye tar/JPEG RGB y lectura HDF5 de
  eventos.

Ambas distribuciones se calculan directamente sobre tiempos completos por
tick. Los percentiles de fases solo diagnostican y **no se suman**. El sensor,
la exposición física, el transporte y el arranque del proceso quedan fuera.

## Integridad

En los mismos ticks se comparan las propuestas RGB, de eventos y fusionadas
contra los productores congelados. Las cajas se emparejan uno a uno por coste
geométrico para no confundir empates de orden. Las emisiones finales se
comparan contra el replay híbrido congelado sin suponer igualdad de IDs de
track. Cualquier divergencia se conserva y limita la equivalencia del piloto.

