# Colab Bridge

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
- Preserva la CLI, los textos EN/ES y el empaquetado. Para una versión, ejecuta python build_windows.py en una copia limpia del commit integrado y verifica el ZIP y su SHA-256. No incluyas estado local, credenciales ni artefactos en Git.
