"""Pluggable inference backend for brain regions.

Defines the InferenceBackend protocol and provides an Ollama
implementation as the default backend. New backends can be
registered by implementing the protocol and configuring via
Django settings.

Key features:
- Protocol-based design for easy pluggability
- Lazy aiohttp session creation
- Configurable via Django settings
"""
from __future__ import annotations

import asyncio
import logging
from typing import Protocol, runtime_checkable

import aiohttp
from django.conf import settings

__all__ = ['InferenceBackend', 'OllamaBackend', 'get_inference_backend']

logger = logging.getLogger(__name__)

DEFAULT_OLLAMA_URL = 'http://localhost:11434'
DEFAULT_MODEL = 'qwen2.5:3b'
DEFAULT_TIMEOUT = 120.0  # 2 min — Ollama may need 30-60s to reload a swapped model
DEFAULT_KEEP_ALIVE = '60m'  # Keep model in VRAM for 60 min — prevents PFC stalling from model eviction


@runtime_checkable
class InferenceBackend(Protocol):
    """Protocol for inference backends.

    Any class implementing generate() and close() with matching
    signatures can be used as an inference backend.
    """

    async def generate(
        self,
        prompt: str,
        system: str = '',
        model: str = DEFAULT_MODEL,
        format: str = '',
        keep_alive: str = DEFAULT_KEEP_ALIVE,
    ) -> str:
        """Generate a completion from the model.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.
            model: Model identifier.
            format: Optional output format ('json' to enforce JSON output).
            keep_alive: How long to keep the model in VRAM after the call.

        Returns:
            The generated text response.
        """
        ...

    async def close(self) -> None:
        """Release any held resources."""
        ...


class OllamaBackend:
    """Default inference backend using local Ollama.

    Args:
        base_url: Ollama server base URL.
        timeout: Request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self._base_url = base_url.rstrip('/')
        self._timeout = timeout
        self._session: aiohttp.ClientSession | None = None
        self._session_lock = asyncio.Lock()

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create the aiohttp session (thread-safe)."""
        async with self._session_lock:
            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=self._timeout),
                )
            return self._session

    async def generate(
        self,
        prompt: str,
        system: str = '',
        model: str = DEFAULT_MODEL,
        format: str = '',
        keep_alive: str = DEFAULT_KEEP_ALIVE,
    ) -> str:
        """Generate a completion via the Ollama API.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.
            model: Ollama model name (e.g. 'qwen2.5:3b').
            format: Optional output format ('json' to enforce valid JSON output).
            keep_alive: How long to keep the model in VRAM after this call.
                Use '0' to unload immediately, '5m' to keep for 5 minutes, etc.

        Returns:
            The generated text response.

        Raises:
            aiohttp.ClientError: If the request fails.
        """
        session = await self._get_session()
        url = f'{self._base_url}/api/generate'

        payload: dict = {
            'model': model,
            'prompt': prompt,
            'stream': False,
            'keep_alive': keep_alive,
        }
        if system:
            payload['system'] = system
        if format:
            payload['format'] = format

        logger.debug('Ollama generate: model=%s prompt_len=%d', model, len(prompt))

        try:
            async with session.post(url, json=payload) as resp:
                resp.raise_for_status()
                data = await resp.json()
                response_text = data.get('response', '')
                logger.debug('Ollama response: %d chars', len(response_text))
                return response_text
        except aiohttp.ClientError as e:
            logger.error('Ollama request failed: %s', e)
            raise
        except TimeoutError:
            logger.error('Ollama request timed out after %.1fs', self._timeout)
            raise

    async def close(self) -> None:
        """Close the underlying HTTP session."""
        if self._session and not self._session.closed:
            await self._session.close()
            self._session = None


def get_inference_backend() -> InferenceBackend:
    """Get the configured inference backend from Django settings.

    Reads ``PYAGENTCRUX_INFERENCE_BACKEND`` from settings to determine
    which backend to instantiate. Currently supports 'ollama'.

    Returns:
        An instance implementing the InferenceBackend protocol.

    Raises:
        ValueError: If the configured backend name is unknown.
    """
    backend_name = getattr(settings, 'PYAGENTCRUX_INFERENCE_BACKEND', 'ollama')

    if backend_name == 'ollama':
        url = getattr(settings, 'PYAGENTCRUX_OLLAMA_URL', DEFAULT_OLLAMA_URL)
        return OllamaBackend(base_url=url)

    raise ValueError(f'Unknown inference backend: {backend_name!r}')
