#!/usr/bin/env bash
set -eu
read -rp 'Modelo: ' model
model=${model%$'\r'}
[[ "$model" =~ ^[a-zA-Z0-9._-]+$ ]] || exit 1
read -rsp 'Clave de la sesión: ' key
key=${key%$'\r'}
printf '\n'
printf 'Authorization: Bearer %s\n' "$key" | curl --noproxy '*' --fail-with-body --silent --show-error \
  -H @- -H 'Content-Type: application/json' \
  --data "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Calcula 17 por 3\"}],\"max_tokens\":512,\"stream\":false}" \
  http://127.0.0.1:18080/v1/chat/completions
printf '\n'
