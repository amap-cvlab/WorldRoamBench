"""Explicit live/replay VLM clients; secrets are never part of configuration artifacts."""
import os
from types import SimpleNamespace

from .artifacts import config_sha256


class ReplayMismatch(RuntimeError):
    pass


class ReplayClient:
    """OpenAI-compatible response replay for tests and recorded protocol validation."""
    mode = 'replay'

    def __init__(self, responses, *, model, request_hashes=None):
        self.responses = list(responses)
        self.model = model
        self.request_hashes = list(request_hashes) if request_hashes is not None else None
        if self.request_hashes is not None and len(self.request_hashes) != len(self.responses):
            raise ValueError('Every replay response must have one request hash')
        self.position = 0
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **request):
        if request.get('model') != self.model:
            raise ReplayMismatch('Replay model mismatch')
        if self.position >= len(self.responses):
            raise ReplayMismatch('Replay exhausted; live fallback is forbidden')
        fingerprint = config_sha256(request)
        if self.request_hashes is not None and fingerprint != self.request_hashes[self.position]:
            raise ReplayMismatch('Replay request/evidence mismatch')
        content = self.responses[self.position]
        self.requests.append(fingerprint)
        self.position += 1
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def live_client(*, base_url, api_key_env='WRB_VLM_API_KEY', timeout=180):
    if not base_url:
        raise ValueError('An explicit VLM endpoint is required')
    key = os.environ.get(api_key_env)
    if not key:
        raise ValueError(f'Missing credential environment variable: {api_key_env}')
    from openai import OpenAI
    return OpenAI(api_key=key, base_url=base_url, timeout=timeout)
