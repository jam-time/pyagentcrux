"""Tests for apps.forge.models -- LoraModel and GenerationJob models."""
from __future__ import annotations

import pytest

from apps.forge.models import GenerationJob, LoraModel


@pytest.mark.django_db
class TestLoraModel:
    """Tests for LoraModel model."""

    def test_create(self) -> None:
        lora = LoraModel.objects.create(name='agent-v1', path='/models/agent.safetensors')
        assert lora.name == 'agent-v1'
        assert lora.is_active is True
        assert lora.trigger_word == ''

    def test_str(self) -> None:
        lora = LoraModel(name='test-lora')
        assert str(lora) == 'test-lora'


@pytest.mark.django_db
class TestGenerationJob:
    """Tests for GenerationJob model."""

    def test_create_default(self) -> None:
        job = GenerationJob.objects.create(prompt='A beautiful sunset')
        assert job.status == 'pending'
        assert job.width == 1024
        assert job.height == 1024
        assert job.steps == 30
        assert job.guidance_scale == 3.5
        assert job.error == ''

    def test_str_truncates(self) -> None:
        job = GenerationJob(prompt='x' * 100, status='completed')
        result = str(job)
        assert 'completed' in result
        assert len(result) < 120

    def test_foreign_key_to_lora(self) -> None:
        lora = LoraModel.objects.create(name='lora-1', path='/models/lora.safetensors')
        job = GenerationJob.objects.create(prompt='test', lora=lora)
        assert job.lora.name == 'lora-1'

    def test_null_lora(self) -> None:
        job = GenerationJob.objects.create(prompt='no lora')
        assert job.lora is None

    def test_null_seed(self) -> None:
        job = GenerationJob.objects.create(prompt='test')
        assert job.seed is None

    def test_custom_dimensions(self) -> None:
        job = GenerationJob.objects.create(
            prompt='portrait',
            width=768,
            height=1344,
            steps=50,
            guidance_scale=7.0,
        )
        assert job.width == 768
        assert job.height == 1344
