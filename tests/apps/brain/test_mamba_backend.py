"""Tests for apps.brain.mamba_backend -- Mamba SSM model loading and inference."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from apps.brain.mamba_backend import (
    _compute_state_norm,
    _tokens_processed,
    checkpoint_cache,
    forward_step,
    load_mamba,
    restore_cache,
    summarize_hidden_state,
)


def _make_mock_cache(
    num_layers: int = 2,
    intermediate_size: int = 4,
    conv_kernel_size: int = 3,
    ssm_state_size: int = 8,
    device: str = 'cpu',
) -> MagicMock:
    """Create a mock MambaCache with real tensors for testing."""
    cache = MagicMock()
    cache.max_batch_size = 1
    cache.intermediate_size = intermediate_size
    cache.ssm_state_size = ssm_state_size
    cache.conv_kernel_size = conv_kernel_size

    cache.conv_states = [
        torch.randn(1, intermediate_size, conv_kernel_size, device=device)
        for _ in range(num_layers)
    ]
    cache.ssm_states = [
        torch.randn(1, intermediate_size, ssm_state_size, device=device)
        for _ in range(num_layers)
    ]
    return cache


class TestLoadMamba:
    """Tests for load_mamba model loading."""

    @patch('apps.brain.mamba_backend.MambaCache')
    @patch('apps.brain.mamba_backend.AutoTokenizer')
    @patch('apps.brain.mamba_backend.MambaForCausalLM')
    def test_load_mamba_calls_from_pretrained(
        self, mock_model_cls: MagicMock, mock_tok_cls: MagicMock, mock_cache_cls: MagicMock,
    ) -> None:
        """load_mamba calls from_pretrained with correct args and returns tuple."""
        mock_model = MagicMock()
        mock_model.to.return_value = mock_model
        mock_model.config = MagicMock()
        mock_model.parameters.return_value = [torch.tensor([1.0])]
        mock_model_cls.from_pretrained.return_value = mock_model

        mock_tokenizer = MagicMock()
        mock_tok_cls.from_pretrained.return_value = mock_tokenizer

        mock_cache = MagicMock()
        mock_cache_cls.return_value = mock_cache

        model, tokenizer, cache = load_mamba('state-spaces/mamba-130m-hf', device='cpu')

        mock_model_cls.from_pretrained.assert_called_once_with(
            'state-spaces/mamba-130m-hf',
            torch_dtype=torch.float16,
        )
        mock_model.to.assert_called_once_with('cpu')
        mock_model.eval.assert_called_once()
        mock_tok_cls.from_pretrained.assert_called_once_with('EleutherAI/gpt-neox-20b')
        mock_cache_cls.assert_called_once_with(
            config=mock_model.config,
            max_batch_size=1,
            dtype=torch.float16,
            device='cpu',
        )

        assert model is mock_model
        assert tokenizer is mock_tokenizer
        assert cache is mock_cache

    @patch('apps.brain.mamba_backend.MambaCache')
    @patch('apps.brain.mamba_backend.AutoTokenizer')
    @patch('apps.brain.mamba_backend.MambaForCausalLM')
    def test_load_mamba_initializes_token_counter(
        self, mock_model_cls: MagicMock, mock_tok_cls: MagicMock, mock_cache_cls: MagicMock,
    ) -> None:
        """load_mamba sets token counter to 0 for the new model."""
        mock_model = MagicMock()
        mock_model.to.return_value = mock_model
        mock_model.config = MagicMock()
        mock_model.parameters.return_value = [torch.tensor([1.0])]
        mock_model_cls.from_pretrained.return_value = mock_model
        mock_tok_cls.from_pretrained.return_value = MagicMock()
        mock_cache_cls.return_value = MagicMock()

        model, _, _ = load_mamba('test-model', device='cpu')
        assert _tokens_processed[id(model)] == 0


class TestForwardStep:
    """Tests for forward_step inference."""

    def test_forward_step_returns_expected_keys(self) -> None:
        """forward_step returns dict with logits, top_tokens, hidden_norm, tokens_processed."""
        vocab_size = 100
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([torch.tensor([1.0])])
        mock_logits = torch.randn(1, 3, vocab_size)
        mock_cache_params = SimpleNamespace(
            conv_states=[torch.randn(1, 4, 3) for _ in range(2)],
            ssm_states=[torch.randn(1, 4, 8) for _ in range(2)],
        )
        mock_output = SimpleNamespace(logits=mock_logits, cache_params=mock_cache_params)
        mock_model.__call__ = MagicMock(return_value=mock_output)
        # Make model callable via __call__
        mock_model.return_value = mock_output

        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.return_value = torch.tensor([[1, 2, 3]])
        mock_tokenizer.decode.side_effect = lambda ids: f'tok_{ids[0]}'

        cache = _make_mock_cache()

        result = forward_step(mock_model, mock_tokenizer, cache, 'hello world')

        assert 'logits' in result
        assert 'top_tokens' in result
        assert 'hidden_norm' in result
        assert 'tokens_processed' in result
        assert len(result['logits']) == vocab_size
        assert len(result['top_tokens']) == 10
        assert isinstance(result['hidden_norm'], float)
        assert result['tokens_processed'] == 3

    def test_forward_step_accumulates_tokens(self) -> None:
        """forward_step increments tokens_processed across calls."""
        vocab_size = 50
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([torch.tensor([1.0])])
        mock_cache_params = SimpleNamespace(
            conv_states=[torch.randn(1, 4, 3) for _ in range(2)],
            ssm_states=[torch.randn(1, 4, 8) for _ in range(2)],
        )
        mock_output = SimpleNamespace(logits=torch.randn(1, 2, vocab_size), cache_params=mock_cache_params)
        mock_model.return_value = mock_output

        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.return_value = torch.tensor([[1, 2]])
        mock_tokenizer.decode.side_effect = lambda ids: 'x'

        cache = _make_mock_cache()

        # Reset counter for this mock model
        _tokens_processed[id(mock_model)] = 0

        r1 = forward_step(mock_model, mock_tokenizer, cache, 'a')
        assert r1['tokens_processed'] == 2

        # Second call
        mock_model.parameters.return_value = iter([torch.tensor([1.0])])
        r2 = forward_step(mock_model, mock_tokenizer, cache, 'b')
        assert r2['tokens_processed'] == 4

    def test_forward_step_top_tokens_have_probabilities(self) -> None:
        """Each top token entry has token, token_id, and probability fields."""
        mock_model = MagicMock()
        mock_model.parameters.return_value = iter([torch.tensor([1.0])])
        mock_cache_params = SimpleNamespace(
            conv_states=[torch.randn(1, 4, 3) for _ in range(2)],
            ssm_states=[torch.randn(1, 4, 8) for _ in range(2)],
        )
        mock_output = SimpleNamespace(logits=torch.randn(1, 1, 20), cache_params=mock_cache_params)
        mock_model.return_value = mock_output

        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.return_value = torch.tensor([[5]])
        mock_tokenizer.decode.side_effect = lambda ids: f't{ids[0]}'

        cache = _make_mock_cache()

        result = forward_step(mock_model, mock_tokenizer, cache, 'test')

        for entry in result['top_tokens']:
            assert 'token' in entry
            assert 'token_id' in entry
            assert 'probability' in entry
            assert 0.0 <= entry['probability'] <= 1.0


class TestCheckpointRestore:
    """Tests for checkpoint_cache and restore_cache round-trip."""

    def test_checkpoint_creates_file(self, tmp_path: Path) -> None:
        """checkpoint_cache writes a file at the specified path."""
        cache = _make_mock_cache()
        ckpt_path = tmp_path / 'cache.pt'

        checkpoint_cache(cache, ckpt_path)

        assert ckpt_path.exists()
        assert not ckpt_path.with_suffix('.tmp').exists()

    def test_checkpoint_creates_parent_dirs(self, tmp_path: Path) -> None:
        """checkpoint_cache creates parent directories if needed."""
        cache = _make_mock_cache()
        ckpt_path = tmp_path / 'nested' / 'dir' / 'cache.pt'

        checkpoint_cache(cache, ckpt_path)

        assert ckpt_path.exists()

    def test_round_trip_preserves_tensor_values(self, tmp_path: Path) -> None:
        """Checkpoint then restore produces cache with identical tensor values."""
        cache = _make_mock_cache(num_layers=3, intermediate_size=8, conv_kernel_size=4, ssm_state_size=16)
        ckpt_path = tmp_path / 'cache.pt'

        # Save original values
        orig_conv = [t.clone() for t in cache.conv_states]
        orig_ssm = [t.clone() for t in cache.ssm_states]

        checkpoint_cache(cache, ckpt_path)
        restored = restore_cache(ckpt_path, device='cpu')

        assert restored is not None
        assert len(restored.conv_states) == 3
        assert len(restored.ssm_states) == 3

        for orig, rest in zip(orig_conv, restored.conv_states):
            assert torch.allclose(orig, rest)

        for orig, rest in zip(orig_ssm, restored.ssm_states):
            assert torch.allclose(orig, rest)

    def test_round_trip_preserves_metadata(self, tmp_path: Path) -> None:
        """Checkpoint then restore preserves cache metadata fields."""
        cache = _make_mock_cache(intermediate_size=16, conv_kernel_size=5, ssm_state_size=32)
        ckpt_path = tmp_path / 'cache.pt'

        checkpoint_cache(cache, ckpt_path)
        restored = restore_cache(ckpt_path, device='cpu')

        assert restored is not None
        assert restored.max_batch_size == 1
        assert restored.intermediate_size == 16
        assert restored.conv_kernel_size == 5
        assert restored.ssm_state_size == 32

    def test_restore_returns_none_for_missing_file(self, tmp_path: Path) -> None:
        """restore_cache returns None when the checkpoint file doesn't exist."""
        result = restore_cache(tmp_path / 'nonexistent.pt', device='cpu')
        assert result is None

    def test_restore_returns_none_for_corrupt_file(self, tmp_path: Path) -> None:
        """restore_cache returns None for a corrupt checkpoint file."""
        corrupt_path = tmp_path / 'corrupt.pt'
        corrupt_path.write_bytes(b'not a valid torch file')

        result = restore_cache(corrupt_path, device='cpu')
        assert result is None

    def test_checkpoint_accepts_string_path(self, tmp_path: Path) -> None:
        """checkpoint_cache accepts a string path (not just Path objects)."""
        cache = _make_mock_cache()
        ckpt_path = str(tmp_path / 'cache.pt')

        checkpoint_cache(cache, ckpt_path)
        assert Path(ckpt_path).exists()

    def test_restore_accepts_string_path(self, tmp_path: Path) -> None:
        """restore_cache accepts a string path."""
        cache = _make_mock_cache()
        ckpt_path = str(tmp_path / 'cache.pt')

        checkpoint_cache(cache, ckpt_path)
        restored = restore_cache(ckpt_path, device='cpu')
        assert restored is not None


class TestSummarizeHiddenState:
    """Tests for summarize_hidden_state introspection."""

    def test_summary_is_json_serializable(self) -> None:
        """summarize_hidden_state returns a fully JSON-serializable dict."""
        cache = _make_mock_cache(num_layers=2)
        summary = summarize_hidden_state(cache)

        # Should not raise
        serialized = json.dumps(summary)
        assert isinstance(serialized, str)

    def test_summary_contains_expected_keys(self) -> None:
        """Summary dict has all expected top-level keys."""
        cache = _make_mock_cache(num_layers=3)
        summary = summarize_hidden_state(cache)

        assert summary['num_layers'] == 3
        assert 'total_conv_norm' in summary
        assert 'total_ssm_norm' in summary
        assert 'combined_norm' in summary
        assert 'layer_norms' in summary
        assert 'top_conv_activations' in summary
        assert 'top_ssm_activations' in summary

    def test_summary_layer_norms_structure(self) -> None:
        """Each layer norm entry has layer index, conv_norm, ssm_norm, total_norm."""
        cache = _make_mock_cache(num_layers=2)
        summary = summarize_hidden_state(cache)

        assert len(summary['layer_norms']) == 2
        for entry in summary['layer_norms']:
            assert 'layer' in entry
            assert 'conv_norm' in entry
            assert 'ssm_norm' in entry
            assert 'total_norm' in entry
            assert isinstance(entry['conv_norm'], float)
            assert isinstance(entry['ssm_norm'], float)

    def test_summary_with_zero_cache(self) -> None:
        """Summary works with all-zero cache tensors."""
        cache = _make_mock_cache(num_layers=1)
        for t in cache.conv_states:
            t.zero_()
        for t in cache.ssm_states:
            t.zero_()

        summary = summarize_hidden_state(cache)

        assert summary['combined_norm'] == 0.0
        assert summary['total_conv_norm'] == 0.0
        assert summary['total_ssm_norm'] == 0.0

    def test_summary_norms_are_non_negative(self) -> None:
        """All norms in the summary are non-negative."""
        cache = _make_mock_cache(num_layers=4)
        summary = summarize_hidden_state(cache)

        assert summary['combined_norm'] >= 0.0
        assert summary['total_conv_norm'] >= 0.0
        assert summary['total_ssm_norm'] >= 0.0
        for entry in summary['layer_norms']:
            assert entry['conv_norm'] >= 0.0
            assert entry['ssm_norm'] >= 0.0
            assert entry['total_norm'] >= 0.0


class TestComputeStateNorm:
    """Tests for _compute_state_norm helper."""

    def test_zero_tensors_give_zero_norm(self) -> None:
        """All-zero cache produces norm of 0."""
        cache = _make_mock_cache()
        for t in cache.conv_states:
            t.zero_()
        for t in cache.ssm_states:
            t.zero_()

        assert _compute_state_norm(cache) == 0.0

    def test_norm_is_positive_for_nonzero_tensors(self) -> None:
        """Non-zero cache produces positive norm."""
        cache = _make_mock_cache()
        # Tensors are random from _make_mock_cache, so norm > 0
        assert _compute_state_norm(cache) > 0.0

    def test_norm_increases_with_larger_values(self) -> None:
        """Scaling tensors up increases the norm."""
        cache = _make_mock_cache()
        norm_small = _compute_state_norm(cache)

        for t in cache.conv_states:
            t.mul_(10.0)
        for t in cache.ssm_states:
            t.mul_(10.0)

        norm_large = _compute_state_norm(cache)
        assert norm_large > norm_small
