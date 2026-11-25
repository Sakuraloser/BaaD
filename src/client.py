import json
import os
import urllib.request


class ChatClient:
    """Call an OpenAI-compatible endpoint with explicit token accounting."""

    def __init__(self, url, model, key_env, temperature=0.0, max_tokens=1024, timeout=120, thinking=None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.key_env = key_env
        self.timeout = timeout
        self.thinking = thinking
        self.identity = {"url": url, "model": model, "temperature": temperature,
                         "max_tokens": max_tokens}

    def complete(self, messages, seed):
        payload = {key: self.identity[key] for key in ("model", "temperature", "max_tokens")}
        payload.update(messages=messages, seed=seed)
        if self.thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.key_env)
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(self.url, json.dumps(payload).encode(), headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            result = json.load(response)
        usage = result.get("usage", {})
        for field in ("prompt_tokens", "completion_tokens"):
            if type(usage.get(field)) is not int or usage[field] < 0:
                raise ValueError("Endpoint must return valid token usage")
        choice = result["choices"][0]
        return {"content": choice["message"]["content"], "usage": usage,
                "finish_reason": choice.get("finish_reason")}
