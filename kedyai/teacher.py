"""Use the installed local teacher. Never download or call a hosted model."""
import http.client
import json
import os
from pathlib import Path
import subprocess
import time

MODEL = "qwen2.5-coder:7b"


def request(path, data=None):
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=180 if data else 4)
    try:
        conn.request("POST" if data else "GET", path,
                     json.dumps(data).encode() if data else None,
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(result.get("error", "Ollama yanıt vermedi"))
        return result
    finally:
        conn.close()


def suggest(question):
    proc = None
    try:
        try:
            tags = request("/api/tags")
        except ConnectionRefusedError:
            exe = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Ollama/ollama.exe"
            if not exe.is_file():
                raise RuntimeError("Ollama bulunamadı. Yerel Ollama servisini aç.")
            env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_NO_CLOUD="1")
            proc = subprocess.Popen([str(exe), "serve"], env=env,
                                    creationflags=subprocess.CREATE_NO_WINDOW,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            for _ in range(30):
                time.sleep(.4)
                try:
                    tags = request("/api/tags")
                    break
                except ConnectionRefusedError:
                    continue
            else:
                raise RuntimeError("Ollama başlatılamadı.")
        if MODEL not in {m["name"] for m in tags["models"]}:
            raise RuntimeError(f"Yerel model bulunamadı: {MODEL}")
        result = request("/api/chat", {
            "model": MODEL, "stream": False, "keep_alive": 0 if proc else "2m",
            "options": {"temperature": .15, "num_ctx": 2048, "num_predict": 240},
            "messages": [
                {"role":"system","content":"Türkçe, kısa ve doğru cevap ver. Emin değilsen belirt. Eksik bilgi varsa sor."},
                {"role":"user","content":question}
            ]})
        return result["message"]["content"].strip()
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)
