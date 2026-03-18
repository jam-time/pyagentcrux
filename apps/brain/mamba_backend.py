"""Mamba SSM backend for continuous brain regions.

Provides model loading, streaming inference with persistent hidden state,
and checkpoint/restore for graceful shutdown/restart. Uses the HuggingFace
transformers pure-Python Mamba implementation (no CUDA kernel compilation
required on Windows).

Key features:
- Load any Mamba model from HuggingFace with float16 on a specified GPU
- Forward step with persistent MambaCache (hidden state carries across calls)
- Atomic checkpoint/restore of cache state for graceful restarts
- Hidden state introspection for brain region health monitoring
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import torch
from transformers import AutoTokenizer, MambaForCausalLM
from transformers.models.mamba.modeling_mamba import MambaCache

__all__ = [
    'checkpoint_cache',
    'forward_step',
    'load_mamba',
    'perturb_cache',
    'restore_cache',
    'summarize_hidden_state',
]

logger = logging.getLogger(__name__)

DEFAULT_DEVICE = 'cuda:1'
DEFAULT_DTYPE = torch.float16
DEFAULT_TOKENIZER = 'EleutherAI/gpt-neox-20b'
TOP_K = 10

# Module-level counter for tokens processed across forward_step calls.
# Keyed by id(model) so multiple models can coexist.
_tokens_processed: dict[int, int] = {}


def load_mamba(
    model_name: str,
    device: str = DEFAULT_DEVICE,
    dtype: torch.dtype = DEFAULT_DTYPE,
) -> tuple[MambaForCausalLM, AutoTokenizer, MambaCache]:
    """Load a Mamba model, tokenizer, and fresh cache.

    Downloads the model from HuggingFace on first call (cached locally
    for subsequent loads).

    Args:
        model_name: HuggingFace model identifier (e.g. 'state-spaces/mamba-130m-hf').
        device: Target CUDA device string.
        dtype: Model precision (float16 recommended for RTX 2060 Super).

    Returns:
        Tuple of (model, tokenizer, cache) ready for forward_step calls.

    Raises:
        OSError: If the model cannot be downloaded or loaded.
    """
    logger.info('Loading Mamba model %s on %s (dtype=%s)', model_name, device, dtype)

    # SECURITY: HuggingFace models are downloaded by name without revision pinning.
    # This is a supply-chain risk — a compromised model repo could serve malicious
    # weights. Pin revisions (commit SHAs) for production deployments:
    #   MambaForCausalLM.from_pretrained(model_name, revision='abc123...', ...)
    model = MambaForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER)

    cache = MambaCache(
        config=model.config,
        max_batch_size=1,
        dtype=dtype,
        device=device,
    )

    _tokens_processed[id(model)] = 0
    param_count = sum(p.numel() for p in model.parameters())
    logger.info('Mamba model %s loaded successfully (%d parameters)', model_name, param_count)

    return model, tokenizer, cache


def forward_step(
    model: MambaForCausalLM,
    tokenizer: AutoTokenizer,
    cache: MambaCache,
    text: str,
) -> dict[str, Any]:
    """Run a forward pass through the model with persistent hidden state.

    The cache carries state across calls, giving the model a continuous
    "stream of consciousness" where prior context influences future outputs
    without re-encoding.

    Args:
        model: A loaded MambaForCausalLM.
        tokenizer: The associated tokenizer.
        cache: Persistent MambaCache (mutated in-place by the model).
        text: Input text to process.

    Returns:
        Dict containing:
        - logits: Raw logits for the last token (list of floats).
        - top_tokens: Top-10 most likely next tokens with probabilities.
        - hidden_norm: L2 norm of the combined conv/ssm state tensors.
        - tokens_processed: Running count of tokens fed through this model.
    """
    device = next(model.parameters()).device
    input_ids = tokenizer.encode(text, return_tensors='pt').to(device)
    num_tokens = input_ids.shape[1]

    # Track cumulative position for cache_position (required when passing cache_params)
    model_id = id(model)
    prev_tokens = _tokens_processed.get(model_id, 0)

    with torch.no_grad():
        if prev_tokens == 0:
            # First call (prefill): process all tokens at once, cache initializes
            outputs = model(input_ids=input_ids, use_cache=True)
            # Copy the returned cache state into our persistent cache
            for i, (conv, ssm) in enumerate(
                zip(outputs.cache_params.conv_states, outputs.cache_params.ssm_states, strict=True),
            ):
                cache.conv_states[i].copy_(conv)
                cache.ssm_states[i].copy_(ssm)
        else:
            # Subsequent calls: feed tokens one at a time through the cache.
            # The SSM recurrence is inherently sequential — each token updates
            # the hidden state, and cache_position=0 tells the model this is
            # a single-step generation (not a position in a sequence).
            single_pos = torch.tensor([0], device=device)
            for j in range(num_tokens):
                token = input_ids[:, j : j + 1]
                outputs = model(
                    input_ids=token,
                    cache_params=cache,
                    cache_position=single_pos,
                    use_cache=True,
                )

    # Update cumulative token count
    _tokens_processed[model_id] = prev_tokens + num_tokens

    # Extract last-token logits
    last_logits = outputs.logits[0, -1, :]  # shape: (vocab_size,)

    # Top-k tokens with probabilities
    probs = torch.softmax(last_logits, dim=-1)
    top_probs, top_indices = torch.topk(probs, k=min(TOP_K, probs.shape[0]))

    top_tokens = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist(), strict=True):
        token_str = tokenizer.decode([idx])
        top_tokens.append({'token': token_str, 'token_id': idx, 'probability': prob})

    # Hidden state norm from cache
    hidden_norm = _compute_state_norm(cache)

    return {
        'logits': last_logits.tolist(),
        'top_tokens': top_tokens,
        'hidden_norm': hidden_norm,
        'tokens_processed': _tokens_processed[model_id],
    }


def checkpoint_cache(cache: MambaCache, path: str | Path) -> None:
    """Serialize cache state tensors to disk atomically.

    Writes to a temporary file first, then renames to the target path
    to prevent corruption from interrupted writes.

    Args:
        cache: The MambaCache to checkpoint.
        path: Destination file path.

    Raises:
        OSError: If the file cannot be written.
    """
    path = Path(path)
    tmp_path = path.with_suffix('.tmp')

    state = {
        'conv_states': [t.cpu() for t in cache.conv_states],
        'ssm_states': [t.cpu() for t in cache.ssm_states],
        'max_batch_size': cache.max_batch_size,
        'intermediate_size': cache.intermediate_size,
        'ssm_state_size': cache.ssm_state_size,
        'conv_kernel_size': cache.conv_kernel_size,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, tmp_path)
    tmp_path.replace(path)
    logger.info('Cache checkpointed to %s (%d layers)', path, len(cache.conv_states))


def restore_cache(
    path: str | Path,
    device: str = DEFAULT_DEVICE,
) -> MambaCache | None:
    """Restore cache state from a checkpoint file.

    Args:
        path: Path to a checkpoint file created by checkpoint_cache.
        device: Device to move restored tensors to.

    Returns:
        Restored MambaCache, or None if the file doesn't exist or is corrupt.
    """
    path = Path(path)

    if not path.exists():
        logger.info('No cache checkpoint at %s', path)
        return None

    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except Exception as e:
        logger.error('Failed to load cache checkpoint from %s: %s', path, e)
        return None

    # Reconstruct cache without needing the original model config.
    # We build the object directly from saved metadata.
    cache = object.__new__(MambaCache)
    cache.max_batch_size = state['max_batch_size']
    cache.intermediate_size = state['intermediate_size']
    cache.ssm_state_size = state['ssm_state_size']
    cache.conv_kernel_size = state['conv_kernel_size']
    cache._dtype = state['conv_states'][0].dtype if state['conv_states'] else DEFAULT_DTYPE
    cache.conv_states = [t.to(device) for t in state['conv_states']]
    cache.ssm_states = [t.to(device) for t in state['ssm_states']]

    logger.info('Cache restored from %s (%d layers)', path, len(cache.conv_states))
    return cache


def perturb_cache(
    cache: MambaCache,
    intensity: float = 0.05,
    target: str = 'ssm',
) -> dict[str, float]:
    """Add Gaussian noise to cache state tensors (REM dream perturbation).

    Simulates the altered neurochemical regime during REM sleep by injecting
    noise into the SSM hidden state. The noise is scaled relative to each
    layer's existing norm so perturbation is proportional, not destructive.

    Args:
        cache: The MambaCache to perturb (mutated in-place).
        intensity: Noise scale as a fraction of each layer's norm (0.05 = 5%).
        target: Which states to perturb: 'ssm' (default), 'conv', or 'both'.

    Returns:
        Dict with pre/post norms for monitoring.
    """
    pre_norm = _compute_state_norm(cache)

    targets = []
    if target in ('ssm', 'both'):
        targets.append(('ssm', cache.ssm_states))
    if target in ('conv', 'both'):
        targets.append(('conv', cache.conv_states))

    for label, states in targets:
        for i, tensor in enumerate(states):
            layer_norm = tensor.norm().item()
            if layer_norm < 1e-8 or not torch.isfinite(tensor).all():
                # Skip NaN/Inf/zero layers — reset them to small random noise
                if not torch.isfinite(tensor).all():
                    tensor.zero_().add_(torch.randn_like(tensor) * 0.01)
                    logger.warning(
                        'Reset NaN/Inf in %s layer %d to small noise', label, i,
                    )
                continue
            noise = torch.randn_like(tensor) * (layer_norm * intensity)
            tensor.add_(noise)
            # Clamp to absolute max norm to prevent accumulation across sessions.
            # A fresh mamba-130m layer has norm ~20-30. Cap at 100 to allow
            # meaningful perturbation while preventing runaway growth.
            absolute_max = 100.0
            new_norm = tensor.norm().item()
            if new_norm > absolute_max:
                tensor.mul_(absolute_max / new_norm)
                logger.info(
                    'Absolute-clamped %s layer %d: %.2f -> %.2f',
                    label, i, new_norm, absolute_max,
                )
            logger.debug(
                'Perturbed %s layer %d: norm=%.2f, noise_scale=%.4f',
                label, i, layer_norm, layer_norm * intensity,
            )

    post_norm = _compute_state_norm(cache)
    # Final NaN/Inf safety: if any layer went bad, zero and re-noise it
    for label, states in targets:
        for i, tensor in enumerate(states):
            if not torch.isfinite(tensor).all():
                tensor.zero_().add_(torch.randn_like(tensor) * 0.01)
                logger.error('Post-perturbation NaN in %s layer %d — reset', label, i)
    post_norm = _compute_state_norm(cache)
    logger.info(
        'Cache perturbed (intensity=%.3f, target=%s): norm %.2f -> %.2f',
        intensity, target, pre_norm, post_norm,
    )
    return {'pre_norm': pre_norm, 'post_norm': post_norm}


def summarize_hidden_state(cache: MambaCache) -> dict[str, Any]:
    """Compute a JSON-serializable summary of the cache hidden state.

    Useful for brain region health monitoring and dashboard display.

    Args:
        cache: The MambaCache to summarize.

    Returns:
        Dict with norms, top activations, and layer count -- all values
        are plain Python floats/ints suitable for json.dumps().
    """
    conv_norms = [t.norm().item() for t in cache.conv_states]
    ssm_norms = [t.norm().item() for t in cache.ssm_states]

    # Per-layer combined norms
    layer_norms = [
        {'layer': i, 'conv_norm': cn, 'ssm_norm': sn, 'total_norm': (cn ** 2 + sn ** 2) ** 0.5}
        for i, (cn, sn) in enumerate(zip(conv_norms, ssm_norms, strict=True))
    ]

    # Top-k activation magnitudes across all layers
    all_conv = torch.cat([t.flatten() for t in cache.conv_states]) if cache.conv_states else torch.tensor([])
    all_ssm = torch.cat([t.flatten() for t in cache.ssm_states]) if cache.ssm_states else torch.tensor([])

    top_conv_vals = torch.tensor([])
    top_ssm_vals = torch.tensor([])

    if all_conv.numel() > 0:
        k = min(TOP_K, all_conv.numel())
        top_conv_vals, _ = torch.topk(all_conv.abs(), k=k)

    if all_ssm.numel() > 0:
        k = min(TOP_K, all_ssm.numel())
        top_ssm_vals, _ = torch.topk(all_ssm.abs(), k=k)

    summary: dict[str, Any] = {
        'num_layers': len(cache.conv_states),
        'total_conv_norm': sum(conv_norms),
        'total_ssm_norm': sum(ssm_norms),
        'combined_norm': _compute_state_norm(cache),
        'layer_norms': layer_norms,
        'top_conv_activations': top_conv_vals.tolist(),
        'top_ssm_activations': top_ssm_vals.tolist(),
    }

    # Validate JSON serializability
    json.dumps(summary)

    return summary


def _compute_state_norm(cache: MambaCache) -> float:
    """Compute combined L2 norm of all conv and ssm state tensors.

    Args:
        cache: The MambaCache to measure.

    Returns:
        Combined L2 norm as a plain float.
    """
    total_sq = 0.0
    for t in cache.conv_states:
        total_sq += t.norm().item() ** 2
    for t in cache.ssm_states:
        total_sq += t.norm().item() ** 2
    return total_sq ** 0.5
