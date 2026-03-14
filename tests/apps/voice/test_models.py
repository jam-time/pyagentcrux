"""Tests for apps.voice.models -- VoiceConfig model."""
from __future__ import annotations

import pytest

from apps.voice.models import VoiceConfig


@pytest.mark.django_db
class TestVoiceConfig:
    """Tests for VoiceConfig model."""

    def test_create_default(self) -> None:
        config = VoiceConfig.objects.create()
        assert config.name == 'default'
        assert config.backend == 'edge'
        assert config.voice_name == 'en-US-AriaNeural'
        assert config.rate == '+0%'
        assert config.pitch == '+0Hz'
        assert config.is_active is True

    def test_str(self) -> None:
        config = VoiceConfig(name='agent-voice', voice_name='en-US-AriaNeural')
        assert str(config) == 'agent-voice (en-US-AriaNeural)'

    def test_custom_values(self) -> None:
        config = VoiceConfig.objects.create(
            name='fast',
            backend='azure',
            voice_name='en-US-JennyNeural',
            rate='+20%',
            pitch='+5Hz',
        )
        assert config.backend == 'azure'
        assert config.rate == '+20%'
