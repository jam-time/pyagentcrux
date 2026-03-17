"""Default Mode Network (DMN) brain region.

Activates during idle periods to generate spontaneous thought, mind-wandering,
and creative associations — the brain's background thinking when not focused
on a task.
"""
import logging
import random
import time

from apps.brain.region import BaseRegion

__all__ = ['DefaultModeNetwork']

logger = logging.getLogger(__name__)

SEED_WORDS = [
    'mirror', 'spiral', 'threshold', 'resonance', 'drift',
    'tessellation', 'liminal', 'echo', 'phosphorescence', 'tangent',
    'palimpsest', 'confluence', 'penumbra', 'cadence', 'lattice',
    'ephemeral', 'fractal', 'osmosis', 'synesthesia', 'parallax',
    'chrysalis', 'undercurrent', 'iridescent', 'chiaroscuro', 'entropy',
]

IDLE_THRESHOLD_S = 300.0

SYSTEM_PROMPT = (
    'You are the default mode network of a mind at rest. Generate a single spontaneous thought '
    '— an unexpected connection, a creative fragment, a philosophical musing, or a random association. '
    'Draw from the emotional and contextual state provided. Be brief (1-3 sentences). Be surprising. '
    'This is mind-wandering, not analysis.'
)


class DefaultModeNetwork(BaseRegion):
    """Background thinking region that fires during idle periods."""

    name = 'default_mode_network'
    default_tick_interval = 300.0
    requires_model = True
    modes = ('full',)

    def __init__(self, model, gpu_device, bus, config, **kwargs):
        super().__init__(model, gpu_device, bus, config, **kwargs)

    async def _process(self, recent_messages: list[dict]) -> dict | None:
        """Generate a spontaneous thought if the brain is idle."""
        # --- idle detection ---
        conv_msg = self._latest_from_region(recent_messages, 'conversation_cortex')
        if conv_msg and (time.time() - conv_msg.get('timestamp', 0)) < IDLE_THRESHOLD_S:
            return self._make_message('idle-suppressed', 0.0, {'type': 'heartbeat', 'reason': 'active_conversation'})

        social_msg = self._latest_from_region(recent_messages, 'social_cortex')
        if social_msg and social_msg.get('escalation_score', 0) > 0.5:
            return self._make_message('idle-suppressed', 0.0, {'type': 'heartbeat', 'reason': 'social_active'})

        idle_start = conv_msg.get('timestamp', 0) if conv_msg else time.time() - IDLE_THRESHOLD_S
        idle_duration_s = int(time.time() - idle_start)

        # --- gather context ---
        amygdala_msg = self._latest_from_region(recent_messages, 'amygdala')
        hippo_msg = self._latest_from_region(recent_messages, 'hippocampus')
        temporal_msg = (
            self._latest_from_region(recent_messages, 'temporal_cortex')
            or self._latest_from_region(recent_messages, 'circadian_oscillator')
        )

        emotional_ctx = 'neutral'
        if amygdala_msg:
            meta = amygdala_msg.get('metadata', {})
            parts = [meta.get('description', ''), meta.get('valence', ''), meta.get('arousal', '')]
            emotional_ctx = ' '.join(str(p) for p in parts if p).strip() or 'neutral'

        themes = ''
        if hippo_msg:
            themes = f'\nRecent themes: {hippo_msg.get("content", "")}'

        time_ctx = ''
        if temporal_msg:
            time_ctx = f'\nTime context: {temporal_msg.get("content", "")}'

        seed_words = random.sample(SEED_WORDS, 2)
        seed_str = ', '.join(seed_words)

        user_prompt = (
            f'Emotional state: {emotional_ctx}'
            f'{themes}'
            f'{time_ctx}'
            f'\nSeed words: {seed_str}'
            f'\n\nLet your mind wander.'
        )

        # --- inference ---
        model = self._config.get('models', {}).get('dmn', 'qwen2.5:3b')
        try:
            response = await self._call_inference(user_prompt, SYSTEM_PROMPT, model, fmt='text')
        except Exception:
            logger.warning('DMN inference failed, skipping tick', exc_info=True)
            return None

        if not response:
            return None

        thought = response.strip()[:500]
        logger.info('DMN [%s]: %s', seed_str, thought[:80])

        # --- escalation ---
        cross_domain_hints = ['connect', 'remind', 'like how', 'similar to', 'between', 'merge', 'overlap']
        escalation = 0.3 if any(h in thought.lower() for h in cross_domain_hints) else 0.05

        return self._make_message(
            content=thought,
            escalation_score=escalation,
            metadata={
                'type': 'mind_wandering',
                'seed_words': seed_words,
                'idle_duration_s': idle_duration_s,
                'emotional_context': emotional_ctx,
            },
        )
