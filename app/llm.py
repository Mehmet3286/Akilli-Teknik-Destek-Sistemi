import json
import os

import httpx


class LLMUnavailableError(RuntimeError):
    pass


class LLMResponseError(RuntimeError):
    pass


class OllamaClient:
    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 180.0,
    ) -> None:
        self.base_url = (base_url or os.getenv(
            "OLLAMA_HOST", "http://127.0.0.1:11434"
        )).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
        self.timeout = httpx.Timeout(timeout_seconds, connect=5.0)

    def status(self) -> dict:
        try:
            response = httpx.get(
                f"{self.base_url}/api/tags", timeout=httpx.Timeout(5.0, connect=2.0)
            )
            response.raise_for_status()
            models = [item["name"] for item in response.json().get("models", [])]
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            return {"available": False, "model": self.model, "error": str(exc)}
        return {
            "available": any(name == self.model or name.startswith(f"{self.model}:") for name in models),
            "model": self.model,
            "installed_models": models,
        }

    def generate(
        self, prompt: str, *, json_mode: bool = False, max_tokens: int = 384
    ) -> dict:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        try:
            response = httpx.post(
                f"{self.base_url}/api/generate", json=payload, timeout=self.timeout
            )
            response.raise_for_status()
            result = response.json()
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            raise LLMUnavailableError(
                f"Ollama modeli '{self.model}' yanıt vermedi: {exc}"
            ) from exc
        text = result.get("response")
        if not isinstance(text, str) or not text.strip():
            raise LLMResponseError("Ollama boş veya geçersiz yanıt döndürdü.")
        return {
            "text": text.strip(),
            "model": result.get("model", self.model),
            "prompt_tokens": int(result.get("prompt_eval_count", 0)),
            "completion_tokens": int(result.get("eval_count", 0)),
            "duration_ms": round(result.get("total_duration", 0) / 1_000_000, 2),
        }

    def generate_json(self, prompt: str, *, max_tokens: int = 256) -> tuple[dict, dict]:
        result = self.generate(prompt, json_mode=True, max_tokens=max_tokens)
        try:
            payload = json.loads(result["text"])
        except json.JSONDecodeError:
            retry = self.generate(
                (
                    f"{prompt}\n\nÖnemli: Yanıtı yalnızca geçerli bir JSON nesnesi "
                    "olarak döndür. Dizgelerdeki satır sonlarını JSON'a uygun kaçır."
                ),
                json_mode=True,
                max_tokens=max_tokens,
            )
            try:
                payload = json.loads(retry["text"])
            except json.JSONDecodeError as exc:
                raise LLMResponseError(
                    "Model yanıtı iki denemede de geçerli JSON biçiminde değildi."
                ) from exc
            result = {
                **retry,
                "duration_ms": round(
                    result["duration_ms"] + retry["duration_ms"], 2
                ),
                "prompt_tokens": result["prompt_tokens"] + retry["prompt_tokens"],
                "completion_tokens": (
                    result["completion_tokens"] + retry["completion_tokens"]
                ),
            }
        if not isinstance(payload, dict):
            raise LLMResponseError("Model yanıtı JSON nesnesi değil.")
        return payload, result
