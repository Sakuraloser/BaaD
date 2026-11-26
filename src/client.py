import json
import os
import urllib.request
import urllib.error


class ChatClient:
    """Call an OpenAI-compatible endpoint with explicit token accounting."""

    def __init__(self, url, model, key_env, temperature=0.0, max_tokens=1024, timeout=120, thinking=None, context_window=None, tokenizer_path=None):
        self.url = url.rstrip("/") + "/chat/completions"
        self.key_env = key_env
        self.timeout = timeout
        self.context_window = context_window
        if context_window:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        self.thinking = thinking
        self.identity = {"url": url, "model": model, "temperature": temperature,
                         "max_tokens": max_tokens}

    def complete(self, messages, seed, stop=None):
        payload = {key: self.identity[key] for key in ("model", "temperature", "max_tokens")}
        payload.update(messages=messages, seed=seed)
        if self.thinking is not None:
            payload["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        if stop:
            payload.update(stop=stop, no_stop_trim=True)
        if self.context_window:
            tokens = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                        **payload.get("chat_template_kwargs", {}))
            if hasattr(tokens, "keys"):
                tokens = tokens["input_ids"]
            available = self.context_window - len(tokens) - 32
            if available <= 0:
                return dict(content="", finish_reason="context_exhausted", requested_max_tokens=0,
                            usage=dict(prompt_tokens=0, completion_tokens=0), estimated_input=len(tokens))
            payload["max_tokens"] = min(payload["max_tokens"], available)
        return self._request(self.url, payload)

    def continue_sequence(self, messages, sequence, seed, stop):
        template_args = {} if self.thinking is None else {"enable_thinking": self.thinking}
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                    add_generation_prompt=True, **template_args) + sequence
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        budget = min(self.identity["max_tokens"], self.context_window - len(ids) - 32)
        if budget <= 0:
            return dict(content="", finish_reason="context_exhausted", estimated_input=len(ids),
                        requested_max_tokens=0, usage=dict(prompt_tokens=0, completion_tokens=0))
        payload = dict(model=self.identity["model"], temperature=self.identity["temperature"],
                       prompt=ids, seed=seed, stop=stop, no_stop_trim=True, max_tokens=budget)
        return self._request(self.url.removesuffix("/chat/completions") + "/completions", payload)

    def _request(self, url, payload):
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.key_env)
        if key:
            headers["Authorization"] = "Bearer " + key
        request = urllib.request.Request(url, json.dumps(payload).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code}: {exc.read(4096).decode(errors='replace')}") from exc
        usage = result.get("usage", {})
        for field in ("prompt_tokens", "completion_tokens"):
            if type(usage.get(field)) is not int or usage[field] < 0:
                raise ValueError("Endpoint must return valid token usage")
        choice = result["choices"][0]
        return {"content": choice["text"] if "text" in choice else choice["message"]["content"], "usage": usage,
                "requested_max_tokens": payload["max_tokens"], "finish_reason": choice.get("finish_reason")}
