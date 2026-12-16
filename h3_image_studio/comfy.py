"""Thin client for ComfyUI's HTTP API: upload a picture, queue a graph, wait for it, fetch the result."""
from __future__ import annotations

import time
import uuid

import requests


class ComfyError(RuntimeError):
    pass


class ComfyClient:
    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")
        self.http = requests.Session()
        self.http.trust_env = False       # ComfyUI is local; a system proxy must not get in between

    def _check(self, response: requests.Response) -> requests.Response:
        if not response.ok:
            raise ComfyError(f"ComfyUI {response.request.method} {response.url} -> {response.status_code}: "
                             f"{response.text[:1500]}")
        return response

    def is_up(self) -> bool:
        try:
            return self.http.get(f"{self.base}/system_stats", timeout=3).ok
        except requests.RequestException:
            return False

    def node_types(self) -> set[str]:
        return set(self._check(self.http.get(f"{self.base}/object_info", timeout=60)).json())

    def model_files(self, folder: str) -> list[str]:
        return self._check(self.http.get(f"{self.base}/models/{folder}", timeout=10)).json()

    def upload_image(self, data: bytes, filename: str) -> str:
        """Puts a picture in ComfyUI's input folder under a unique name; returns the name LoadImage must use."""
        name = f"{uuid.uuid4().hex[:12]}_{filename}"
        reply = self._check(self.http.post(f"{self.base}/upload/image", files={"image": (name, data, "image/png")},
                                           data={"type": "input", "overwrite": "true"}, timeout=300))
        return reply.json()["name"]

    def queue(self, graph: dict) -> str:
        reply = self.http.post(f"{self.base}/prompt", json={"prompt": graph, "client_id": uuid.uuid4().hex}, timeout=30)
        if reply.status_code == 400:
            raise ComfyError("ComfyUI refused the graph: " + _node_errors(reply.json()))
        return self._check(reply).json()["prompt_id"]

    def wait(self, prompt_id: str, timeout: float = 3600, poll: float = 1.0) -> dict:
        """Blocks until the graph finished; returns its history entry. Raises ComfyError if it failed."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            entry = self._check(self.http.get(f"{self.base}/history/{prompt_id}", timeout=30)).json().get(prompt_id)
            if entry:
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyError(_execution_error(status))
                return entry
            time.sleep(poll)
        raise ComfyError(f"ComfyUI did not finish within {timeout:.0f} s")

    def view(self, filename: str, subfolder: str, kind: str) -> bytes:
        reply = self._check(self.http.get(f"{self.base}/view", timeout=600,
                                          params={"filename": filename, "subfolder": subfolder, "type": kind}))
        return reply.content

    def free_memory(self) -> None:
        """Unloads every model, e.g. so the prompt-enhancer LLM does not share VRAM with the 21 GB image model."""
        self.http.post(f"{self.base}/free", json={"unload_models": True, "free_memory": True}, timeout=30)


def _node_errors(body: dict) -> str:
    parts = [body.get("error", {}).get("message", "")]
    for node_id, info in (body.get("node_errors") or {}).items():
        for err in info.get("errors", []):
            parts.append(f"node {node_id} ({info.get('class_type')}): {err.get('message')} {err.get('details', '')}")
    return "; ".join(p for p in parts if p)


def _execution_error(status: dict) -> str:
    for kind, data in status.get("messages", []):
        if kind == "execution_error":
            return f"{data.get('node_type')}: {data.get('exception_message', '').strip()}"
    return "ComfyUI reported an error"
