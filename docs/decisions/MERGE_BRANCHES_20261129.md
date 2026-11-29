# Integración de ramas históricas — 2026-11-29

## Decisión y método

Se conectaron a **publish-main** las 17 ramas no ancestrales, conservando su
historia como segundos padres y manteniendo intacto el código vigente. Es la
opción elegida: «Historial e índice; mantener el código vigente».

La decisión coincide con ADR-0046 y dos revisiones independientes.
**external_detection** verificó las parejas local/remota por SHA y advirtió que
incorporar los árboles reintroduciría miles de rutas históricas.
**review_intake** concluyó que son líneas divergentes anteriores al squash
histórico, no trabajo moderno omitido, y recomendó conectarlas como segundos
padres sin reemplazar el árbol actual. La campaña activa queda fuera de esta
operación y requiere un merge normal independiente.

- Clon aislado: E:/PHASE_TTC_MAIN_INTEGRATION_20261129
- Rama: publish-main
- Base tras fetch y fast-forward de origin/main:
  [3ef1611574647e6375f83657819809c4fc701eea](https://github.com/Kripta-Studios/phase-ttc/commit/3ef1611574647e6375f83657819809c4fc701eea)
- Árbol base: 6908f395ed84453090b25ff4267da4b7fcc59968

Cada integración tiene dos padres: la cabecera acumulada y la punta histórica.
Su árbol es exactamente el del primer padre. Se usó **git commit-tree** para no
materializar árboles históricos en exFAT. Cada punta fue comparada con su
merge-base; ADR-0046 y las revisiones justifican la retención histórica.

## Índice navegable

“Rutas” cuenta diferencias entre merge-base y punta. Los enlaces de merges
locales funcionarán en GitHub cuando se publique esta cabecera.

| # | Rama | Punta | Merge | Base | Rutas / grupos | Retención |
|---:|---|---|---|---|---|---|
| 1 | a4-s1-train8192-lambda8-v1 | [946f7a8](https://github.com/Kripta-Studios/phase-ttc/commit/946f7a8a20ef1e30c8a2c9fb50e8da9ee1caf859) | [5c8f344](https://github.com/Kripta-Studios/phase-ttc/commit/5c8f34471e5adc3a2064178ceba84546d2491e7b) | e8f233e | 4: configs 2, scripts 1, tests 1 | Receta experimental. |
| 2 | a6-transport-adapter-v1-isolated | [074d84a](https://github.com/Kripta-Studios/phase-ttc/commit/074d84aff9907356c7fbe71798ba1113ba17fe51) | [038eb24](https://github.com/Kripta-Studios/phase-ttc/commit/038eb240149b13487225719d0de39e3d7814d196) | 8da438b | 2: scripts 2 | Adaptador experimental. |
| 3 | fix/swarm-audit-20261011-v12 | [169fd01](https://github.com/Kripta-Studios/phase-ttc/commit/169fd0124708423f4788bf4da56ce207942d0dde) | [0bb3761](https://github.com/Kripta-Studios/phase-ttc/commit/0bb37611403679484db4e8286c3236a605e40a9d) | b44443a | 329: docs 250, operational 49, tests 21 | Auditoría histórica. |
| 4 | fix/swarm-audit-20261011-v13 | [22246db](https://github.com/Kripta-Studios/phase-ttc/commit/22246dbe28ebbbab96a7852390de789ad5ef0a47) | [f49fe41](https://github.com/Kripta-Studios/phase-ttc/commit/f49fe417f0a51892bbdc6f4491a6fc928d6e6637) | da068eb | 34: operational 10, docs 9, tests 8 | Auditoría histórica. |
| 5 | fix/swarm-audit-20261011-v14 | [4c40ce5](https://github.com/Kripta-Studios/phase-ttc/commit/4c40ce58d36a740237c2880b257ba49764b52a90) | [f3b81de](https://github.com/Kripta-Studios/phase-ttc/commit/f3b81defe9d123913778d964da35482065084705) | da068eb | 84: docs 41, operational 20, tests 11 | Auditoría histórica. |
| 6 | fix/v11-teacher-read-contract | [5c0981d](https://github.com/Kripta-Studios/phase-ttc/commit/5c0981d3a355a38f18de17fd5e91c53848b51761) | [234effd](https://github.com/Kripta-Studios/phase-ttc/commit/234effdf22539f844cf52509c1e3468b1b84ba76) | 57b39cb | 221: src 73, tests 70, scripts 48 | Cubierta/evolucionada por V11. |
| 7 | fix/v18-ci-20261016 | [5ab5f27](https://github.com/Kripta-Studios/phase-ttc/commit/5ab5f2720ab6ff5570c913922fa430943ceff2b1) | [c983ec1](https://github.com/Kripta-Studios/phase-ttc/commit/c983ec1122536b24f468dd0c640aa1e7a3ccdb16) | 4ae9931 | 406: scripts 148, tests 114, src 69 | CI histórica; se conserva la actual. |
| 8 | fix/v8-integrity-provenance | [c4ff731](https://github.com/Kripta-Studios/phase-ttc/commit/c4ff731a969fb42a70c24ba9ef444d6bc81b1637) | [67835a4](https://github.com/Kripta-Studios/phase-ttc/commit/67835a4c69aa3f9dfa8965f27f73938717d34126) | 03faa70 | 27: scripts 11, src 11, tests 3 | Parches equivalentes ya presentes. |
| 9 | scientific-recovery-v10-stage70-76-architecture | [021e376](https://github.com/Kripta-Studios/phase-ttc/commit/021e376e407edf45d4385ad152c30f6dfcf9d6c2) | [7430d4b](https://github.com/Kripta-Studios/phase-ttc/commit/7430d4bafc8ece2ca163e1b5e3cc7b76cbf3fa1f) | 57b39cb | 178: src 58, tests 53, scripts 40 | Arquitectura histórica. |
| 10 | scientific-recovery-v11-h16-replication | [c5a9f3b](https://github.com/Kripta-Studios/phase-ttc/commit/c5a9f3b7b56f298cf2bc48d3ed737b707bf71a2b) | [4fb2201](https://github.com/Kripta-Studios/phase-ttc/commit/4fb22017d0017064ca8f4b969372f3a3ff0f00fa) | fd16d81 | 1: docs 1 | Réplica documental. |
| 11 | scientific-recovery-v11-stage70-76-capacity | [05ff0cd](https://github.com/Kripta-Studios/phase-ttc/commit/05ff0cd62cea53311962c2e66c04ecc5d56539da) | [8c9e727](https://github.com/Kripta-Studios/phase-ttc/commit/8c9e727e693f5b6ba8cf1524888b7d978ca65edf) | 57b39cb | 221: src 73, tests 70, scripts 48 | Capacidad histórica. |
| 12 | scientific-recovery-v12-efficient-context | [1a686e3](https://github.com/Kripta-Studios/phase-ttc/commit/1a686e338a1145c6794bec0704bdae4cda95f06d) | [fcb5d40](https://github.com/Kripta-Studios/phase-ttc/commit/fcb5d403088214df4bb37f8614f9848903ef32d7) | b44443a | 311: docs 248, operational 47, tests 14 | Receta histórica. |
| 13 | scientific-recovery-v13-rgb-port | [4f83ad5](https://github.com/Kripta-Studios/phase-ttc/commit/4f83ad512f249792d3bceb0ce407669ec4abbe76) | [a2af35c](https://github.com/Kripta-Studios/phase-ttc/commit/a2af35c42660e07a06b39e5bbee1a8c85983bb75) | da068eb | 274: docs 197, operational 61, tests 16 | Puerto RGB histórico. |
| 14 | scientific-recovery-v16-multimodal-validation | [9d0af59](https://github.com/Kripta-Studios/phase-ttc/commit/9d0af59dd3fd507490712512b0dbfc4f6c651b39) | [0f19a06](https://github.com/Kripta-Studios/phase-ttc/commit/0f19a062b6b9b243d0613f07c03b9438a844e4d9) | da068eb | **2.412**: docs 2.225, operational 154, tests 31 | Sustituida por TRAIN40; restaurarla degradaría el árbol. |
| 15 | scientific-recovery-v19-decision-recovery | [0821d6c](https://github.com/Kripta-Studios/phase-ttc/commit/0821d6c405af0cf9967ddd8cacc57f1475c6ad54) | [f60cf98](https://github.com/Kripta-Studios/phase-ttc/commit/f60cf98c35aaa79304910643a65dbfc65024f41c) | fb41681 | 56: operational 24, tests 17, docs 12 | Diagnóstico histórico. |
| 16 | scientific-recovery-v9-stage63-rawtime-risk | [7f44774](https://github.com/Kripta-Studios/phase-ttc/commit/7f4477473f71b7a3e6ceebebcbe3e9f6780891b2) | [2787cfc](https://github.com/Kripta-Studios/phase-ttc/commit/2787cfccac382220a4ea4a7d3b47e843e0158f43) | 4c9240e | 1: scripts 1 | Experimento histórico. |
| 17 | scientific-recovery-v9-stage66-69-risk-geometry | [a501cb5](https://github.com/Kripta-Studios/phase-ttc/commit/a501cb5a3c3379cb9203e8cf28c8753f5b690f18) | [417ad82](https://github.com/Kripta-Studios/phase-ttc/commit/417ad823d296ab19080d397af5d32328c02b9764) | 5a877f6 | 7: scripts 4, docs 1, tests 1 | Experimento histórico. |

## Acceso completo al contenido

Git conserva los objetos sin duplicarlos en un archivo paralelo:

    git diff --name-status <merge-base> <tip>
    git log --oneline <merge-base>..<tip>
    git show <tip>:ruta/al/archivo
    git show --no-patch --pretty=raw <merge>

## Conflictos y verificación

No hubo conflictos de archivo porque no se combinaron árboles antiguos. La
retención del primer padre fue deliberada y comprobada por rama. Se conservaron
CI, contratos, builds y mediciones vigentes; V16 no reintrodujo 2.412 rutas.

Controles ejecutados:

1. las 17 referencias origin coinciden por SHA con source;
2. las 17 puntas son ancestros de la cabecera;
3. cada merge tiene dos padres y la punta indicada como segundo;
4. cada árbol de merge es idéntico al de su primer padre;
5. el diff de árbol de 3ef1611 a 417ad82 es vacío;
6. git branch -r --no-merged HEAD no devuelve referencias pendientes;
7. no se ejecutó push.

El único cambio de árbol posterior es este documento.
