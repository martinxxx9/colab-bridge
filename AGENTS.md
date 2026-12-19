# Colab Bridge

## Equipo de modelos

| Rol | Modelo | Uso |
| --- | --- | --- |
| Builder | DeepSeek Flash (OpenCode, gratis), Astra o Neon | El que se prefiera en cada tarea, según ganas, velocidad o cuota |
| Review final | Sonnet 5.5 low → Opus 5.5 low | Todo diff no trivial; Opus solo si toca algo sensible |
| Scout / clerk | DeepSeek si está libre; si no, Luna 5.6 low o Hydrogen | Búsqueda, resúmenes, commits y descripciones de PR |

- Un builder por tarea, de principio a fin: no se cambia de modelo a mitad.
- El revisor nunca es de la misma familia que el builder. Si el builder fue DeepSeek, el fallback de review (cuando no hay Sonnet/Opus) es Astra o Neon, nunca DeepSeek; si fue Astra o Neon, el fallback puede ser DeepSeek.
- Scout y clerk no usan el mismo modelo que el builder en ese momento, para no compartir límite de ritmo.
- Review final: sesión nueva, solo lectura, con `git diff main...rama` y los criterios de aceptación. Devuelve hallazgos con archivo y línea, ordenados por gravedad; no edita. Si el diff es trivial (menos de 5 líneas), se omite.
  - Prompt base: "Revisa este diff contra los criterios de aceptación. Lista solo defectos reales (corrección, regresiones, seguridad) con archivo y línea. Si no hay hallazgos, dilo."

## Contexto y tokens

- El hilo es efímero; el repo es la memoria. Las decisiones van a `docs/decisions.md`, a la descripción del PR o al código, no al chat.
- Al empezar un hilo nuevo, referenciar el PR, commit o archivo; no pegar transcripciones.
- No releer el repo entero: buscar con grep/glob y leer solo lo necesario. Leer un archivo antes de editarlo.
- No generar `context.md` de traspaso salvo corte obligado a mitad de tarea; en ese caso, 10 líneas: objetivo, estado, siguiente paso, test que falla.

## Entrega mediante pull request

- Trabaja en una rama por tarea desde origin/main actualizado. Usa feature/, fix/, refactor/, docs/, chore/ o release/. Respeta los cambios locales y los worktrees de otros hilos.
- Nunca hagas push directo a main ni fuerces el historial. Antes de publicar revisa el diff completo, los secretos y los archivos incluidos.
- Cuando el usuario pida subir cambios a GitHub, publica únicamente la rama y abre o actualiza una PR hacia main. Describe el motivo, los cambios, las pruebas y resultados, los riesgos y los pasos manuales pendientes.
- Revisa el diff de la PR, resuelve los comentarios y espera a que pase la verificación de GitHub Actions para la última revisión. Si falla, corrige en la misma rama y repite las pruebas. No omitas controles.
- Si solo se pide subir cambios, entrega el enlace para revisión. Si se pide integrar o publicar una versión, usa Squash and merge tras la revisión y el CI satisfactorio. Sincroniza la copia local limpia de main con git pull --ff-only origin main. GitHub elimina automáticamente la rama remota de la PR tras el merge.
- Tras sincronizar la rama estable, comprueba que la PR está integrada, que la rama local de la tarea sigue en el SHA aprobado y que ningún worktree, hilo ni otra PR la utiliza. Si todo coincide, elimina esa rama local con `git branch -d` y actualiza las referencias con `git fetch --prune origin`. Si Git rechaza el borrado tras un squash, conserva la rama e informa del motivo. Nunca fuerces el borrado ni elimines ramas estables, compartidas o con trabajo pendiente.
- Publica etiquetas y releases únicamente cuando se soliciten, sobre el commit integrado en main.

## Verificación

- Usa Python 3.12 en Windows con requirements-win.txt. Ejecuta python -m unittest discover -s tests con BRIDGE_OFFLINE=1, QT_QPA_PLATFORM=offscreen y COLAB_T3_HOME temporal. No uses cuentas, sesiones ni GPU reales sin autorización.
- Preserva la CLI, los textos EN/ES/GL y el empaquetado. Para una versión, ejecuta python build_windows.py en una copia limpia del commit integrado y verifica el ZIP y su SHA-256. No incluyas estado local, credenciales ni artefactos en Git.
