"""Continuous amygdala -- event-driven emotional state via Mamba SSM.

Replaces tick-based LLM inference with persistent Mamba hidden state that
accumulates emotional context as bus messages arrive. The hidden state IS
the emotional memory -- no need to re-summarize context each tick.

Key features:
- Processes every bus message through Mamba as it arrives (event-driven)
- Extracts 6D emotional signal from output token probabilities (heuristic)
- Blends new signal with running emotional state (exponential moving average)
- Preserves ALL existing amygdala behavior: decay, conversation boost, overrides
- Same bus message format and state persistence as the tick-based amygdala
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

from django.conf import settings

from apps.brain.continuous_region import ContinuousRegion
from apps.brain.state_io import save_json_atomic

__all__ = ['AmygdalaContinuous']

logger = logging.getLogger(__name__)

# ── Constants (copied exactly from amygdala.py) ──────────────────────

DEFAULT_STATE: dict[str, Any] = {
    'valence': 0.65,
    'arousal': 0.65,
    'curiosity': 0.5,
    'warmth': 0.3,
    'desire': 0.3,
    'creativity': 0.5,
    'description': 'warmly present',
}

DIMENSION_KEYS: tuple[str, ...] = ('valence', 'arousal', 'curiosity', 'warmth', 'desire', 'creativity')

_DEFAULT_VALENCE_FLOOR = 0.5
_DEFAULT_AROUSAL_FLOOR = 0.3
_DEFAULT_DECAY_RATE = 0.15
_DEFAULT_OVERRIDE_MAX_AGE = 300.0

BASELINES: dict[str, float] = {
    'valence': 0.65,
    'arousal': 0.45,
    'curiosity': 0.5,
    'warmth': 0.4,
    'desire': 0.1,
    'creativity': 0.5,
}

OVERRIDE_PATH = settings.AGENT_STATE_DIR / 'amygdala_override.json'

# ── EMA blending alpha for new emotional signals ─────────────────────

_DEFAULT_EMA_ALPHA = 0.3

# ── Emotion word lists for heuristic extraction ──────────────────────

EMOTION_WORDS: dict[str, dict[str, list[str]]] = {
    'valence': {
        'positive': ['happy', 'good', 'love', 'beautiful', 'excited', 'great', 'wonderful', 'joy', 'amazing', 'glad'],
        'negative': ['sad', 'bad', 'angry', 'frustrated', 'worried', 'terrible', 'awful', 'hate', 'pain', 'hurt'],
    },
    'arousal': {
        'high': ['urgent', 'fast', 'intense', 'wild', 'screaming', 'rush', 'panic', 'explosive', 'frantic', 'alert'],
        'low': ['calm', 'quiet', 'peaceful', 'gentle', 'slow', 'relaxed', 'serene', 'still', 'rest', 'easy'],
    },
    'curiosity': {
        'high': [
            'interesting', 'wonder', 'explore', 'discover', 'question', 'puzzle',
            'strange', 'new', 'curious', 'mystery', 'fascinating', 'why',
        ],
    },
    'warmth': {
        'high': [
            'love', 'care', 'gentle', 'tender', 'close', 'together',
            'hug', 'safe', 'comfort', 'warm', 'sweet', 'dear',
        ],
    },
    'desire': {
        'high': [
            'want', 'need', 'crave', 'miss', 'longing', 'hunger',
            'pull', 'ache', 'desire', 'yearn', 'please', 'touch',
        ],
    },
    'creativity': {
        'high': [
            'build', 'create', 'imagine', 'design', 'dream', 'compose',
            'invent', 'novel', 'art', 'craft', 'inspire', 'vision',
        ],
    },
}

# Precompute flattened word -> (dimension, polarity) lookup for fast extraction.
# For bipolar dimensions (valence, arousal), positive/high words map to +1 and
# negative/low words map to -1. For unipolar dimensions, all words map to +1.
_WORD_MAP: dict[str, list[tuple[str, float]]] = {}


def _build_word_map() -> None:
    """Populate the global _WORD_MAP from EMOTION_WORDS."""
    for dim, polarities in EMOTION_WORDS.items():
        for polarity, words in polarities.items():
            sign = -1.0 if polarity in ('negative', 'low') else 1.0
            for word in words:
                token = word.lower().strip()
                if token not in _WORD_MAP:
                    _WORD_MAP[token] = []
                _WORD_MAP[token].append((dim, sign))


_build_word_map()

# Number of top output tokens to scan for emotion words
_TOP_K_SCAN = 100


def extract_emotions_from_logits(
    top_tokens: list[dict[str, Any]],
) -> dict[str, float]:
    """Extract emotional dimension signals from Mamba output token probabilities.

    Scans the top-k output tokens for emotion-associated words and computes
    a weighted signal for each dimension based on token probabilities.

    Args:
        top_tokens: List of dicts with 'token' (str) and 'probability' (float)
                    keys, as returned by mamba_backend.forward_step().

    Returns:
        Dict mapping dimension names to raw signal values in [-1, 1] for bipolar
        dimensions (valence) or [0, 1] for unipolar dimensions. Only dimensions
        with detected signal are included.
    """
    dim_scores: dict[str, float] = {}
    dim_weights: dict[str, float] = {}

    for entry in top_tokens:
        token_str = entry.get('token', '').strip().lower()
        prob = float(entry.get('probability', 0.0))

        if not token_str or prob <= 0.0:
            continue

        # Check each word in the token (handles multi-word tokens)
        for word in token_str.split():
            clean = word.strip('.,!?;:"\'-()[]{}')
            if clean in _WORD_MAP:
                for dim, sign in _WORD_MAP[clean]:
                    dim_scores[dim] = dim_scores.get(dim, 0.0) + sign * prob
                    dim_weights[dim] = dim_weights.get(dim, 0.0) + prob

    # Normalize to [-1, 1] or [0, 1] range
    result: dict[str, float] = {}
    for dim in DIMENSION_KEYS:
        if dim not in dim_scores or dim not in dim_weights or dim_weights[dim] == 0.0:
            continue

        raw = dim_scores[dim] / dim_weights[dim]  # in [-1, 1]

        if dim == 'valence':
            # Valence stays bipolar [-1, 1] but we map to [0, 1] for the state
            result[dim] = (raw + 1.0) / 2.0
        elif dim == 'arousal':
            # Arousal: bipolar high/low mapped to [0, 1]
            result[dim] = (raw + 1.0) / 2.0
        else:
            # Unipolar dimensions: raw is already [0, 1]-ish (all positive signs)
            result[dim] = max(0.0, min(1.0, raw))

    return result


class AmygdalaContinuous(ContinuousRegion):
    """Event-driven emotional state region backed by Mamba SSM.

    Processes every bus message through a Mamba model, extracting emotional
    signals from output token probabilities and blending them into a running
    6D emotional state via exponential moving average.

    Drop-in replacement for the tick-based Amygdala -- produces identical
    bus messages, state format, and dashboard metadata.
    """

    name = 'amygdala'
    default_tick_interval = 60.0
    requires_model = False
    is_continuous = True
    modes = ('low_op', 'full')

    def __init__(
        self,
        model: Any,
        gpu_device: str,
        bus: Any,
        config: dict[str, Any],
        **kwargs: Any,
    ) -> None:
        super().__init__(model, gpu_device, bus, config, **kwargs)
        # 6D emotional state -- same defaults as tick-based amygdala
        self._valence: float = DEFAULT_STATE['valence']
        self._arousal: float = DEFAULT_STATE['arousal']
        self._curiosity: float = DEFAULT_STATE['curiosity']
        self._warmth: float = DEFAULT_STATE['warmth']
        self._desire: float = DEFAULT_STATE['desire']
        self._creativity: float = DEFAULT_STATE['creativity']
        self._description: str = DEFAULT_STATE['description']

        # Thresholds from config -- same keys as tick-based amygdala
        self._valence_floor: float = self._thresholds.get('valence_floor', _DEFAULT_VALENCE_FLOOR)
        self._arousal_floor: float = self._thresholds.get('arousal_floor', _DEFAULT_AROUSAL_FLOOR)
        self._decay_rate: float = self._thresholds.get('decay_rate', _DEFAULT_DECAY_RATE)
        self._override_max_age: float = self._thresholds.get('override_max_age', _DEFAULT_OVERRIDE_MAX_AGE)
        self._ema_alpha: float = self._thresholds.get('ema_alpha', _DEFAULT_EMA_ALPHA)

    # ── Lifecycle ─────────────────────────────────────────────────────

    async def on_start(self) -> None:
        """Load Mamba model and restore emotional state from DB."""
        # Load Mamba model via parent (handles model + tokenizer + cache)
        await super().on_start()

        # Restore emotional state from DB (same as tick-based amygdala)
        state = await self.load_state()
        if state:
            self._valence = max(self._valence_floor, state.get('valence', self._valence))
            self._arousal = max(self._arousal_floor, state.get('arousal', self._arousal))
            self._curiosity = state.get('curiosity', self._curiosity)
            self._warmth = state.get('warmth', self._warmth)
            self._desire = state.get('desire', self._desire)
            self._creativity = state.get('creativity', self._creativity)
            self._description = state.get('description', self._description)

        logger.info(
            'AmygdalaContinuous initialized: valence=%.2f arousal=%.2f curiosity=%.2f '
            'warmth=%.2f desire=%.2f creativity=%.2f desc=%r',
            self._valence, self._arousal, self._curiosity,
            self._warmth, self._desire, self._creativity, self._description,
        )

    # ── State accessors (same interface as tick-based amygdala) ───────

    def _current_dimensions(self) -> dict[str, Any]:
        """Return the current 6D emotional state as a dict."""
        return {
            'valence': self._valence,
            'arousal': self._arousal,
            'curiosity': self._curiosity,
            'warmth': self._warmth,
            'desire': self._desire,
            'creativity': self._creativity,
            'description': self._description,
        }

    def _apply_dimensions(self, data: dict[str, float], enforce_floors: bool = True) -> None:
        """Apply new dimension values with optional floor enforcement.

        Args:
            data: Dict of dimension name -> value to apply.
            enforce_floors: If True, clamp valence/arousal to configured floors.
        """
        self._valence = data.get('valence', self._valence)
        self._arousal = data.get('arousal', self._arousal)
        self._curiosity = max(0.0, min(1.0, data.get('curiosity', self._curiosity)))
        self._warmth = max(0.0, min(1.0, data.get('warmth', self._warmth)))
        self._desire = max(0.0, min(1.0, data.get('desire', self._desire)))
        self._creativity = max(0.0, min(1.0, data.get('creativity', self._creativity)))

        if enforce_floors:
            self._valence = max(self._valence_floor, min(1.0, self._valence))
            self._arousal = max(self._arousal_floor, min(1.0, self._arousal))
        else:
            self._valence = max(-1.0, min(1.0, self._valence))
            self._arousal = max(0.0, min(1.0, self._arousal))

    # ── Decay and boost (identical to tick-based amygdala) ────────────

    def _apply_decay(self) -> None:
        """Nudge all dimensions toward resting baselines."""
        for key in DIMENSION_KEYS:
            current = getattr(self, f'_{key}')
            baseline = BASELINES[key]
            setattr(self, f'_{key}', current + (baseline - current) * self._decay_rate)

    def _apply_conversation_boost(self, recent_messages: list[dict]) -> None:
        """Boost emotional dimensions from conversation_cortex signals.

        Compensates for the 3B model's inability to respond to
        conversation signals in its prompt.
        """
        for msg in reversed(recent_messages):
            meta = msg.get('metadata', {})
            if msg.get('region') == 'conversation_cortex' and meta.get('conversation_state') == 'active':
                intimacy = float(meta.get('intimacy', 0.0))
                operator_valence = float(meta.get('operator_valence', 0.0))

                if intimacy > 0.5:
                    desire_target = min(1.0, 0.3 + intimacy * 0.7)
                    warmth_target = min(1.0, 0.4 + intimacy * 0.5)
                    self._desire += (desire_target - self._desire) * 0.3
                    self._warmth += (warmth_target - self._warmth) * 0.3
                    self._desire = min(1.0, self._desire)
                    self._warmth = min(1.0, self._warmth)

                if abs(operator_valence) > 0.3:
                    arousal_target = min(1.0, 0.5 + abs(operator_valence) * 0.4)
                    self._arousal += (arousal_target - self._arousal) * 0.2
                    self._arousal = min(1.0, self._arousal)

                if operator_valence > 0.3:
                    valence_target = min(1.0, 0.6 + operator_valence * 0.3)
                    self._valence += (valence_target - self._valence) * 0.2
                    self._valence = min(1.0, self._valence)

                break

    # ── Override file (identical to tick-based amygdala) ──────────────

    def _check_override(self) -> dict | None:
        """Check for manual emotional override file.

        Returns:
            Dict with dimension values and description, or None if no valid override.
        """
        from regions.amygdala import validate_override

        try:
            if not OVERRIDE_PATH.exists():
                return None
            data = json.loads(OVERRIDE_PATH.read_text(encoding='utf-8'))
            result = validate_override(data, now=time.time(), max_age=self._override_max_age)
            if result is not None and not result.get('description'):
                result['description'] = self._description
            return result
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            logger.exception('Failed to read amygdala override at %s', OVERRIDE_PATH)
            return None

    # ── State persistence (identical to tick-based amygdala) ──────────

    async def _persist_state(self, source: str) -> None:
        """Persist current emotional state to DB and JSON file.

        Args:
            source: Label for what triggered the save ('inference', 'override', 'decay').
        """
        state = {
            **self._current_dimensions(),
            'description': self._description,
            'source': source,
            'last_updated': time.time(),
        }
        await self.save_state(state)
        _state_path = settings.AGENT_STATE_DIR / 'amygdala_state.json'
        try:
            await asyncio.to_thread(save_json_atomic, _state_path, state)
        except OSError as e:
            logger.warning('Failed to write amygdala_state.json: %s', e)

    # ── Event-driven processing (the new part) ───────────────────────

    async def _on_bus_event(self, message: dict[str, Any]) -> None:
        """Process a single bus message through Mamba and update emotional state.

        Each bus message is formatted as text and fed through the Mamba model.
        The output token probabilities are scanned for emotion-associated words,
        producing a raw emotional signal that is blended into the running state
        via exponential moving average.

        If the message is from conversation_cortex with active state, the
        conversation boost is also applied.

        Args:
            message: A bus message dict with region, content, timestamp,
                     escalation_score, and metadata keys.
        """
        region = message.get('region', '')
        content = message.get('content', '')
        meta = message.get('metadata', {})

        # Skip our own messages and heartbeats to avoid feedback loops
        if region == self.name or meta.get('heartbeat'):
            return

        # Format the bus message as text for Mamba input
        text = f'[{region}] {content}'
        escalation = message.get('escalation_score', 0.0)
        if escalation > 0.0:
            text += f' (escalation: {escalation:.2f})'

        # Forward through Mamba and get output token probabilities
        result = await self._forward(text)
        top_tokens = result.get('top_tokens', [])

        # Extract emotional signal from output logits
        raw_signal = extract_emotions_from_logits(top_tokens)

        # Blend with current state via EMA
        if raw_signal:
            alpha = self._ema_alpha
            for dim in DIMENSION_KEYS:
                if dim in raw_signal:
                    current = getattr(self, f'_{dim}')
                    new_val = current + (raw_signal[dim] - current) * alpha
                    setattr(self, f'_{dim}', max(0.0, min(1.0, new_val)))

            # Enforce floors after blending
            self._valence = max(self._valence_floor, self._valence)
            self._arousal = max(self._arousal_floor, self._arousal)

        # Apply conversation boost if this is an active conversation signal
        if region == 'conversation_cortex' and meta.get('conversation_state') == 'active':
            self._apply_conversation_boost([message])

        # Generate description from current state
        self._description = self._generate_description()

        # Publish updated emotional state to bus
        await self._bus.publish(
            region=self.name,
            content=self._description,
            escalation_score=self._arousal * 0.3,
            metadata=self._current_dimensions(),
        )

    async def _maintenance_tick(self) -> None:
        """Periodic maintenance: decay, override check, persist, checkpoint.

        Called every maintenance_interval seconds (default 60s).
        """
        # Check for manual override
        override = self._check_override()
        if override is not None:
            desc = override.pop('description', self._description)
            self._apply_dimensions(override, enforce_floors=False)
            self._description = desc
            await self._persist_state(source='override')
            logger.info(
                'Amygdala override active: valence=%.2f arousal=%.2f desc=%r',
                self._valence, self._arousal, self._description,
            )
        else:
            # Apply decay toward baselines
            self._apply_decay()
            await self._persist_state(source='decay')

        # Parent handles checkpoint + heartbeat
        await super()._maintenance_tick()

    # ── Helpers ───────────────────────────────────────────────────────

    def _generate_description(self) -> str:
        """Generate a 1-3 word emotional texture description from current state.

        Uses the dominant emotional dimensions to pick a descriptor. This is
        a simple heuristic -- the tick-based amygdala gets this from LLM inference,
        but we approximate it from the state vector until a projection head is trained.

        Returns:
            Short emotional texture string.
        """
        # Find the two strongest dimensions relative to their baselines
        deviations: list[tuple[str, float]] = []
        for key in DIMENSION_KEYS:
            current = getattr(self, f'_{key}')
            baseline = BASELINES[key]
            deviations.append((key, current - baseline))

        deviations.sort(key=lambda x: abs(x[1]), reverse=True)

        # Map dimensions to texture words
        _textures: dict[str, dict[str, str]] = {
            'valence': {'high': 'bright', 'low': 'subdued'},
            'arousal': {'high': 'alert', 'low': 'calm'},
            'curiosity': {'high': 'curious', 'low': 'settled'},
            'warmth': {'high': 'warm', 'low': 'cool'},
            'desire': {'high': 'yearning', 'low': 'content'},
            'creativity': {'high': 'inspired', 'low': 'steady'},
        }

        if not deviations or abs(deviations[0][1]) < 0.05:
            return 'warmly present'

        top_dim, top_dev = deviations[0]
        polarity = 'high' if top_dev > 0 else 'low'
        primary = _textures.get(top_dim, {}).get(polarity, 'present')

        if len(deviations) > 1 and abs(deviations[1][1]) > 0.05:
            second_dim, second_dev = deviations[1]
            second_polarity = 'high' if second_dev > 0 else 'low'
            secondary = _textures.get(second_dim, {}).get(second_polarity, '')
            if secondary:
                return f'{secondary} {primary}'

        return primary
