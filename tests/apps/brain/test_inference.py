"""Tests for apps.brain.inference — OllamaBackend and get_inference_backend."""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import pytest

from apps.brain.inference import (
    DEFAULT_KEEP_ALIVE,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TIMEOUT,
    OllamaBackend,
    get_inference_backend,
)


class TestOllamaBackend:
    """Tests for the OllamaBackend class."""

    def test_init_defaults(self) -> None:
        """Default init uses localhost URL and 30s timeout."""
        backend = OllamaBackend()
        assert backend._base_url == DEFAULT_OLLAMA_URL
        assert backend._timeout == DEFAULT_TIMEOUT

    def test_init_custom_url(self) -> None:
        """Custom base_url is stored with trailing slash stripped."""
        backend = OllamaBackend(base_url='http://gpu-server:11434/', timeout=60.0)
        assert backend._base_url == 'http://gpu-server:11434'
        assert backend._timeout == 60.0

    @pytest.mark.asyncio
    async def test_generate_formats_request_correctly(self) -> None:
        """generate() sends the correct payload to Ollama's /api/generate endpoint."""
        backend = OllamaBackend(base_url='http://test:11434')

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json = AsyncMock(return_value={'response': 'Hello world'})
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_session = AsyncMock(spec=aiohttp.ClientSession)
        mock_session.post = MagicMock(return_value=mock_response)
        mock_session.closed = False

        backend._session = mock_session

        result = await backend.generate(
            prompt='Say hello',
            system='You are helpful',
            model='qwen2.5:3b',
            format='json',
        )

        assert result == 'Hello world'
        mock_session.post.assert_called_once()
        call_args = mock_session.post.call_args
        assert call_args[0][0] == 'http://test:11434/api/generate'

        payload = call_args[1]['json']
        assert payload['model'] == 'qwen2.5:3b'
        assert payload['prompt'] == 'Say hello'
        assert payload['system'] == 'You are helpful'
        assert payload['format'] == 'json'
        assert payload['stream'] is False

    @pytest.mark.asyncio
    async def test_generate_omits_optional_fields(self) -> None:
        """generate() omits system and format from payload when not provided."""
        backend = OllamaBackend(base_url='http://test:11434')

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json = AsyncMock(return_value={'response': 'ok'})
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_session = AsyncMock(spec=aiohttp.ClientSession)
        mock_session.post = MagicMock(return_value=mock_response)
        mock_session.closed = False

        backend._session = mock_session

        await backend.generate(prompt='Hi')

        payload = mock_session.post.call_args[1]['json']
        assert 'system' not in payload
        assert 'format' not in payload
        assert payload['keep_alive'] == DEFAULT_KEEP_ALIVE

    @pytest.mark.asyncio
    async def test_generate_handles_timeout(self) -> None:
        """generate() propagates TimeoutError from aiohttp."""
        backend = OllamaBackend(base_url='http://test:11434')

        mock_response = AsyncMock()
        mock_response.__aenter__ = AsyncMock(side_effect=TimeoutError('timed out'))
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_session = AsyncMock(spec=aiohttp.ClientSession)
        mock_session.post = MagicMock(return_value=mock_response)
        mock_session.closed = False

        backend._session = mock_session

        with pytest.raises(TimeoutError):
            await backend.generate(prompt='slow request')

    @pytest.mark.asyncio
    async def test_generate_handles_connection_error(self) -> None:
        """generate() propagates aiohttp.ClientError."""
        backend = OllamaBackend(base_url='http://test:11434')

        mock_response = AsyncMock()
        mock_response.__aenter__ = AsyncMock(
            side_effect=aiohttp.ClientConnectionError('Connection refused'),
        )
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_session = AsyncMock(spec=aiohttp.ClientSession)
        mock_session.post = MagicMock(return_value=mock_response)
        mock_session.closed = False

        backend._session = mock_session

        with pytest.raises(aiohttp.ClientError):
            await backend.generate(prompt='offline')

    @pytest.mark.asyncio
    async def test_generate_returns_empty_string_on_missing_response_key(self) -> None:
        """generate() returns '' if the JSON response lacks a 'response' key."""
        backend = OllamaBackend(base_url='http://test:11434')

        mock_response = AsyncMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json = AsyncMock(return_value={'model': 'qwen2.5:3b'})
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock(return_value=False)

        mock_session = AsyncMock(spec=aiohttp.ClientSession)
        mock_session.post = MagicMock(return_value=mock_response)
        mock_session.closed = False

        backend._session = mock_session

        result = await backend.generate(prompt='test')
        assert result == ''

    @pytest.mark.asyncio
    async def test_close_closes_session(self) -> None:
        """close() closes the underlying aiohttp session."""
        backend = OllamaBackend()
        mock_session = AsyncMock(spec=aiohttp.ClientSession)
        mock_session.closed = False
        backend._session = mock_session

        await backend.close()
        mock_session.close.assert_awaited_once()
        assert backend._session is None

    @pytest.mark.asyncio
    async def test_close_noop_when_no_session(self) -> None:
        """close() is a no-op when no session has been created."""
        backend = OllamaBackend()
        await backend.close()  # Should not raise


class TestGetInferenceBackend:
    """Tests for the get_inference_backend factory function."""

    def test_returns_ollama_backend_by_default(self) -> None:
        """Default backend is OllamaBackend."""
        with patch('apps.brain.inference.settings') as mock_settings:
            mock_settings.PYAGENTCRUX_INFERENCE_BACKEND = 'ollama'
            mock_settings.PYAGENTCRUX_OLLAMA_URL = 'http://localhost:11434'
            backend = get_inference_backend()

        assert isinstance(backend, OllamaBackend)

    def test_raises_on_unknown_backend(self) -> None:
        """Unknown backend name raises ValueError."""
        with patch('apps.brain.inference.settings') as mock_settings:
            mock_settings.PYAGENTCRUX_INFERENCE_BACKEND = 'openai'
            with pytest.raises(ValueError, match='Unknown inference backend'):
                get_inference_backend()
