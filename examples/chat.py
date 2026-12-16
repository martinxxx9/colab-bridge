"""Cliente de ejemplo para la API local de Colab Bridge. Solo biblioteca estándar."""
from getpass import getpass
import json
from urllib.request import Request, build_opener, ProxyHandler
from urllib.parse import urlsplit


def main():
    base = input("URL base [http://127.0.0.1:18080/v1]: ").strip() or "http://127.0.0.1:18080/v1"
    if urlsplit(base).hostname != "127.0.0.1" or not base.startswith("http://127.0.0.1:"):
        raise SystemExit("Este ejemplo requiere el túnel local.")
    model = input("Modelo: ").strip()
    key = getpass("Clave de la sesión: ")
    payload = {"model": model, "messages": [{"role": "user", "content": "¿Cuánto es 17 por 3?"}],
               "max_tokens": 512, "stream": False}
    request = Request(base.rstrip("/") + "/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    request.add_unredirected_header("Authorization", "Bearer " + key)
    with build_opener(ProxyHandler({})).open(request, timeout=600) as response:
        print(json.load(response)["choices"][0]["message"]["content"])


if __name__ == "__main__":
    main()
