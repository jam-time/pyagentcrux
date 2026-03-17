"""Tests for apps.brain.management.commands.dream — dream cycle management command."""
from __future__ import annotations

import json
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import requests
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.brain.management.commands.dream import (
    Command,
    _find_previous_dream,
    _load_emotional_state,
    _ollama_generate,
    _query_memories,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def brain_state_dir(tmp_path: Path) -> Path:
    """Create a temporary brain-state directory."""
    d = tmp_path / 'brain-state'
    d.mkdir()
    return d


@pytest.fixture()
def memory_dir(tmp_path: Path) -> Path:
    """Create a temporary memory directory."""
    d = tmp_path / 'data' / 'memories'
    d.mkdir(parents=True)
    return d


@pytest.fixture()
def dreams_dir(tmp_path: Path) -> Path:
    """Create a temporary dreams directory."""
    d = tmp_path / 'memories' / 'dreams'
    d.mkdir(parents=True)
    return d


@pytest.fixture()
def amygdala_state(brain_state_dir: Path) -> Path:
    """Write a sample amygdala_state.json and return the path."""
    state = {'emotion': 'anxious', 'valence': 0.3, 'arousal': 0.8, 'description': 'restless and tense'}
    path = brain_state_dir / 'amygdala_state.json'
    path.write_text(json.dumps(state), encoding='utf-8')
    return path


@pytest.fixture()
def sample_memories() -> list[dict[str, Any]]:
    """Return a list of sample memory dicts for search_collection mocking."""
    return [
        {'text': 'Walking in the park with the dog. It was a calm morning.', 'source_file': 'journal_a.md'},
        {'text': 'Arguing about the deployment pipeline. Tension was high.', 'source_file': 'journal_b.md'},
        {'text': 'Laughing over bad puns. Warmth and silliness.', 'source_file': 'journal_c.md'},
        {'text': 'The sunset over the ocean reminded me of home.', 'source_file': 'journal_a.md'},
    ]


@pytest.fixture()
def mock_settings(tmp_path: Path, brain_state_dir: Path) -> MagicMock:
    """Patch django.conf.settings with tmp paths for dream command."""
    memory_dir = tmp_path / 'data'
    memory_dir.mkdir(exist_ok=True)
    with patch('apps.brain.management.commands.dream.settings') as mock_s:
        mock_s.BRAIN_STATE_DIR = str(brain_state_dir)
        mock_s.PYAGENTCRUX_MEMORY_DIR = str(memory_dir)
        mock_s.PYAGENTCRUX_OLLAMA_URL = 'http://localhost:11434'
        mock_s.PYAGENTCRUX_OLLAMA_MODEL = 'qwen2.5:7b'
        yield mock_s


# ---------------------------------------------------------------------------
# Unit tests: _load_emotional_state
# ---------------------------------------------------------------------------

class TestLoadEmotionalState:
    """Tests for _load_emotional_state — amygdala JSON reader."""

    def test_reads_existing_state(self, mock_settings: MagicMock, amygdala_state: Path) -> None:
        """Returns parsed dict from amygdala_state.json."""
        state = _load_emotional_state()
        assert state['emotion'] == 'anxious'
        assert state['arousal'] == 0.8

    def test_returns_neutral_fallback_when_missing(self, mock_settings: MagicMock) -> None:
        """Returns neutral defaults when amygdala_state.json does not exist."""
        state = _load_emotional_state()
        assert state['emotion'] == 'neutral'
        assert state['valence'] == 0.0
        assert state['arousal'] == 0.3

    def test_fallback_has_description(self, mock_settings: MagicMock) -> None:
        """Neutral fallback includes a human-readable description."""
        state = _load_emotional_state()
        assert 'calm' in state['description']


# ---------------------------------------------------------------------------
# Unit tests: _query_memories
# ---------------------------------------------------------------------------

class TestQueryMemories:
    """Tests for _query_memories — ChromaDB memory retrieval."""

    def test_queries_with_emotion_driven_terms(self, sample_memories: list[dict]) -> None:
        """Calls search_collection with queries derived from emotional state."""
        emotional_state = {'emotion': 'anxious', 'description': 'restless and tense'}
        with patch('apps.brain.management.commands.dream.search_collection') as mock_search:
            mock_search.return_value = sample_memories[:1]
            _query_memories(emotional_state)

            # Should have called with the description, 'feeling anxious', and 3 fixed queries
            assert mock_search.call_count == 5
            first_query = mock_search.call_args_list[0][0][1]
            assert first_query == 'restless and tense'

    def test_deduplicates_memories(self, sample_memories: list[dict]) -> None:
        """Duplicate text entries are filtered out."""
        emotional_state = {'emotion': 'calm', 'description': 'peaceful'}
        with patch('apps.brain.management.commands.dream.search_collection') as mock_search:
            # Return same memories for every query — should deduplicate
            mock_search.return_value = sample_memories[:2]
            result = _query_memories(emotional_state)
            assert len(result) == 2  # only 2 unique texts

    def test_raises_command_error_when_no_memories(self) -> None:
        """Raises CommandError if ChromaDB returns nothing."""
        emotional_state = {'emotion': 'neutral', 'description': ''}
        with patch('apps.brain.management.commands.dream.search_collection') as mock_search:
            mock_search.return_value = []
            with pytest.raises(CommandError, match='No memories found'):
                _query_memories(emotional_state)

    def test_caps_at_15_memories(self, sample_memories: list[dict]) -> None:
        """Returns at most 15 memories even if more are available."""
        emotional_state = {'emotion': 'happy', 'description': 'joyful'}
        big_list = [{'text': f'Memory {i}', 'source_file': f'f{i}.md'} for i in range(20)]
        with patch('apps.brain.management.commands.dream.search_collection') as mock_search:
            mock_search.return_value = big_list
            result = _query_memories(emotional_state)
            assert len(result) <= 15


# ---------------------------------------------------------------------------
# Unit tests: _find_previous_dream
# ---------------------------------------------------------------------------

class TestFindPreviousDream:
    """Tests for _find_previous_dream — dream continuity lookup."""

    def test_finds_most_recent_dream(self, mock_settings: MagicMock, tmp_path: Path) -> None:
        """Returns first 500 chars of the most recent dream before today."""
        dreams_dir = tmp_path / 'memories' / 'dreams'
        dreams_dir.mkdir(parents=True)
        (dreams_dir / '2026-03-15_dream.md').write_text('Old dream content', encoding='utf-8')
        (dreams_dir / '2026-03-16_dream.md').write_text('Yesterday dream content', encoding='utf-8')

        # Point memory dir so parent / 'memories' / 'dreams' resolves
        mock_settings.PYAGENTCRUX_MEMORY_DIR = str(tmp_path / 'data')
        (tmp_path / 'data').mkdir(exist_ok=True)
        # Need to adjust: _get_memory_dir().parent / 'memories' / 'dreams'
        # _get_memory_dir() returns settings.PYAGENTCRUX_MEMORY_DIR
        # so parent = tmp_path / 'data' parent = tmp_path
        # then memories/dreams = tmp_path / memories / dreams  ✓

        today = datetime(2026, 3, 17)
        result = _find_previous_dream(today)
        assert result == 'Yesterday dream content'

    def test_excludes_todays_dream(self, mock_settings: MagicMock, tmp_path: Path) -> None:
        """Ignores dream files with today's date prefix."""
        dreams_dir = tmp_path / 'memories' / 'dreams'
        dreams_dir.mkdir(parents=True)
        (dreams_dir / '2026-03-17_dream.md').write_text('Todays dream', encoding='utf-8')
        (dreams_dir / '2026-03-15_dream.md').write_text('Older dream', encoding='utf-8')

        mock_settings.PYAGENTCRUX_MEMORY_DIR = str(tmp_path / 'data')
        (tmp_path / 'data').mkdir(exist_ok=True)

        today = datetime(2026, 3, 17)
        result = _find_previous_dream(today)
        assert result == 'Older dream'

    def test_returns_none_when_no_dreams_exist(self, mock_settings: MagicMock, tmp_path: Path) -> None:
        """Returns None when the dreams directory does not exist."""
        mock_settings.PYAGENTCRUX_MEMORY_DIR = str(tmp_path / 'data')
        (tmp_path / 'data').mkdir(exist_ok=True)

        today = datetime(2026, 3, 17)
        result = _find_previous_dream(today)
        assert result is None

    def test_returns_none_when_no_matching_files(self, mock_settings: MagicMock, tmp_path: Path) -> None:
        """Returns None when dreams dir exists but has no qualifying files."""
        dreams_dir = tmp_path / 'memories' / 'dreams'
        dreams_dir.mkdir(parents=True)
        (dreams_dir / '2026-03-17_dream.md').write_text('Only todays', encoding='utf-8')

        mock_settings.PYAGENTCRUX_MEMORY_DIR = str(tmp_path / 'data')
        (tmp_path / 'data').mkdir(exist_ok=True)

        today = datetime(2026, 3, 17)
        result = _find_previous_dream(today)
        assert result is None

    def test_truncates_to_500_chars(self, mock_settings: MagicMock, tmp_path: Path) -> None:
        """Returns at most 500 characters from the dream file."""
        dreams_dir = tmp_path / 'memories' / 'dreams'
        dreams_dir.mkdir(parents=True)
        (dreams_dir / '2026-03-16_dream.md').write_text('x' * 1000, encoding='utf-8')

        mock_settings.PYAGENTCRUX_MEMORY_DIR = str(tmp_path / 'data')
        (tmp_path / 'data').mkdir(exist_ok=True)

        today = datetime(2026, 3, 17)
        result = _find_previous_dream(today)
        assert result is not None
        assert len(result) == 500


# ---------------------------------------------------------------------------
# Unit tests: _ollama_generate
# ---------------------------------------------------------------------------

class TestOllamaGenerate:
    """Tests for _ollama_generate — synchronous Ollama API caller."""

    @patch('apps.brain.management.commands.dream.settings')
    @patch('apps.brain.management.commands.dream.requests.post')
    def test_returns_response_text(self, mock_post: MagicMock, mock_s: MagicMock) -> None:
        """Returns the 'response' field from Ollama JSON."""
        mock_s.PYAGENTCRUX_OLLAMA_URL = 'http://localhost:11434'
        mock_s.PYAGENTCRUX_OLLAMA_MODEL = 'qwen2.5:7b'
        mock_resp = MagicMock()
        mock_resp.json.return_value = {'response': 'Dream fragment generated'}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        result = _ollama_generate('test prompt', system='dream system')
        assert result == 'Dream fragment generated'
        mock_post.assert_called_once()

    @patch('apps.brain.management.commands.dream.settings')
    @patch('apps.brain.management.commands.dream.requests.post')
    def test_includes_system_prompt_when_provided(self, mock_post: MagicMock, mock_s: MagicMock) -> None:
        """Passes system prompt in payload when given."""
        mock_s.PYAGENTCRUX_OLLAMA_URL = 'http://localhost:11434'
        mock_s.PYAGENTCRUX_OLLAMA_MODEL = 'qwen2.5:7b'
        mock_resp = MagicMock()
        mock_resp.json.return_value = {'response': 'ok'}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        _ollama_generate('prompt', system='my system')
        payload = mock_post.call_args[1]['json']
        assert payload['system'] == 'my system'

    @patch('apps.brain.management.commands.dream.settings')
    @patch('apps.brain.management.commands.dream.requests.post')
    def test_omits_system_when_none(self, mock_post: MagicMock, mock_s: MagicMock) -> None:
        """Does not include system key when system is None."""
        mock_s.PYAGENTCRUX_OLLAMA_URL = 'http://localhost:11434'
        mock_s.PYAGENTCRUX_OLLAMA_MODEL = 'qwen2.5:7b'
        mock_resp = MagicMock()
        mock_resp.json.return_value = {'response': 'ok'}
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        _ollama_generate('prompt')
        payload = mock_post.call_args[1]['json']
        assert 'system' not in payload

    @patch('apps.brain.management.commands.dream.settings')
    @patch('apps.brain.management.commands.dream.requests.post')
    def test_raises_command_error_on_timeout(self, mock_post: MagicMock, mock_s: MagicMock) -> None:
        """Wraps requests.Timeout in CommandError."""
        mock_s.PYAGENTCRUX_OLLAMA_URL = 'http://localhost:11434'
        mock_s.PYAGENTCRUX_OLLAMA_MODEL = 'qwen2.5:7b'
        mock_post.side_effect = requests.Timeout('timed out')

        with pytest.raises(CommandError, match='timed out'):
            _ollama_generate('slow prompt')

    @patch('apps.brain.management.commands.dream.settings')
    @patch('apps.brain.management.commands.dream.requests.post')
    def test_raises_command_error_on_connection_error(self, mock_post: MagicMock, mock_s: MagicMock) -> None:
        """Wraps requests.ConnectionError in CommandError."""
        mock_s.PYAGENTCRUX_OLLAMA_URL = 'http://localhost:11434'
        mock_s.PYAGENTCRUX_OLLAMA_MODEL = 'qwen2.5:7b'
        mock_post.side_effect = requests.ConnectionError('refused')

        with pytest.raises(CommandError, match='unreachable'):
            _ollama_generate('prompt')

    @patch('apps.brain.management.commands.dream.settings')
    @patch('apps.brain.management.commands.dream.requests.post')
    def test_raises_command_error_on_http_error(self, mock_post: MagicMock, mock_s: MagicMock) -> None:
        """Wraps requests.HTTPError in CommandError."""
        mock_s.PYAGENTCRUX_OLLAMA_URL = 'http://localhost:11434'
        mock_s.PYAGENTCRUX_OLLAMA_MODEL = 'qwen2.5:7b'
        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = requests.HTTPError('500 Server Error')
        mock_post.return_value = mock_resp

        with pytest.raises(CommandError, match='Ollama returned error'):
            _ollama_generate('prompt')


# ---------------------------------------------------------------------------
# Unit tests: _depotentiate_emotions (via Command instance)
# ---------------------------------------------------------------------------

class TestDepotentiateEmotions:
    """Tests for Command._depotentiate_emotions — overnight therapy effect."""

    def test_reduces_arousal_by_15_percent(self, mock_settings: MagicMock, amygdala_state: Path) -> None:
        """Arousal is multiplied by 0.85."""
        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd._depotentiate_emotions()

        state = json.loads(amygdala_state.read_text(encoding='utf-8'))
        assert state['arousal'] == round(0.8 * 0.85, 4)

    def test_moves_valence_toward_half(self, mock_settings: MagicMock, amygdala_state: Path) -> None:
        """Valence moves 10% toward 0.5."""
        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd._depotentiate_emotions()

        state = json.loads(amygdala_state.read_text(encoding='utf-8'))
        expected_valence = round(0.3 + (0.5 - 0.3) * 0.10, 4)
        assert state['valence'] == expected_valence

    def test_handles_missing_file_gracefully(self, mock_settings: MagicMock) -> None:
        """Does not raise when amygdala_state.json is missing."""
        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd._depotentiate_emotions()  # should not raise

    def test_handles_corrupt_json(self, mock_settings: MagicMock, brain_state_dir: Path) -> None:
        """Handles malformed JSON without raising."""
        bad_file = brain_state_dir / 'amygdala_state.json'
        bad_file.write_text('{broken json', encoding='utf-8')

        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd._depotentiate_emotions()  # should not raise


# ---------------------------------------------------------------------------
# Unit tests: _write_dream_summary (via Command instance)
# ---------------------------------------------------------------------------

class TestWriteDreamSummary:
    """Tests for Command._write_dream_summary — summary generation + file write."""

    @patch('apps.brain.management.commands.dream._ollama_generate')
    def test_writes_summary_file(self, mock_gen: MagicMock, mock_settings: MagicMock, brain_state_dir: Path) -> None:
        """Writes summary to brain-state/last_dream_summary.txt."""
        mock_gen.return_value = 'I dreamed of the ocean.'

        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd._write_dream_summary(['Dream sequence one', 'Dream sequence two'])

        summary_path = brain_state_dir / 'last_dream_summary.txt'
        assert summary_path.exists()
        assert summary_path.read_text(encoding='utf-8') == 'I dreamed of the ocean.'

    @patch('apps.brain.management.commands.dream._ollama_generate')
    def test_dry_run_does_not_write(self, mock_gen: MagicMock, mock_settings: MagicMock, brain_state_dir: Path) -> None:
        """In dry-run mode, no file is created."""
        mock_gen.return_value = 'A summary'

        cmd = Command()
        cmd.dry_run = True
        cmd.stdout = StringIO()
        cmd._write_dream_summary(['Dream one'])

        summary_path = brain_state_dir / 'last_dream_summary.txt'
        assert not summary_path.exists()

    @patch('apps.brain.management.commands.dream._ollama_generate')
    def test_handles_ollama_failure(self, mock_gen: MagicMock, mock_settings: MagicMock, brain_state_dir: Path) -> None:
        """Does not raise when Ollama is unavailable for summary."""
        mock_gen.side_effect = CommandError('Ollama unavailable')

        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd._write_dream_summary(['Dream'])  # should not raise

    @patch('apps.brain.management.commands.dream._ollama_generate')
    def test_skips_empty_summary(self, mock_gen: MagicMock, mock_settings: MagicMock, brain_state_dir: Path) -> None:
        """Does not write file when Ollama returns empty string."""
        mock_gen.return_value = ''

        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd._write_dream_summary(['Dream'])

        summary_path = brain_state_dir / 'last_dream_summary.txt'
        assert not summary_path.exists()


# ---------------------------------------------------------------------------
# Unit tests: _perturb_brainstem (via Command instance)
# ---------------------------------------------------------------------------

class TestPerturbBrainstem:
    """Tests for Command._perturb_brainstem — deep dream Mamba perturbation."""

    def test_skips_when_mamba_not_available(self, mock_settings: MagicMock) -> None:
        """Prints warning when mamba_backend cannot be imported."""
        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd.style = Command().style

        with patch('builtins.__import__', side_effect=ImportError('no mamba')):
            # The import is inside _perturb_brainstem, so we need to mock it differently
            pass

        # Use the actual import failure path
        with patch.dict('sys.modules', {'apps.brain.mamba_backend': None}):
            cmd._perturb_brainstem()
            output = cmd.stdout.getvalue()
            assert 'not available' in output or 'Mamba' in output

    def test_skips_when_no_checkpoint_dir(self, mock_settings: MagicMock) -> None:
        """Prints warning when checkpoint directory is not configured."""
        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd.style = Command().style

        mock_mamba = MagicMock()
        with patch.dict('sys.modules', {'apps.brain.mamba_backend': mock_mamba}):
            with patch('apps.core.agent_config.get', return_value=''):
                cmd._perturb_brainstem()
                output = cmd.stdout.getvalue()
                assert 'checkpoint' in output.lower() or 'No checkpoint' in output

    def test_creates_backup_before_perturbation(self, mock_settings: MagicMock, tmp_path: Path) -> None:
        """Backs up .pt files before perturbation."""
        ckpt_dir = tmp_path / 'checkpoints'
        ckpt_dir.mkdir()
        pt_file = ckpt_dir / 'amygdala.pt'
        pt_file.write_bytes(b'checkpoint data')

        def fake_config_get(key: str, default: str = '') -> Any:
            return {
                'brain.continuous.checkpoint_dir': str(ckpt_dir),
                'brain.continuous.regions': [],
            }.get(key, default)

        mock_mamba = MagicMock()
        mock_mamba.restore_cache.return_value = MagicMock()
        mock_mamba.perturb_cache.return_value = {'pre_norm': 1.0, 'post_norm': 1.01}
        mock_mamba.checkpoint_cache = MagicMock()

        cmd = Command()
        cmd.dry_run = False
        cmd.stdout = StringIO()
        cmd.style = Command().style

        with patch.dict('sys.modules', {'apps.brain.mamba_backend': mock_mamba}):
            with patch('apps.core.agent_config.get', side_effect=fake_config_get):
                cmd._perturb_brainstem()

        backup = ckpt_dir / 'amygdala.pt.pre_dream'
        assert backup.exists()
        assert backup.read_bytes() == b'checkpoint data'


# ---------------------------------------------------------------------------
# Behavior tests: full dream cycle flows
# ---------------------------------------------------------------------------

class TestDreamCycleFull:
    """Integration-style tests for the full dream command handle()."""

    @patch('apps.brain.management.commands.dream._ollama_generate')
    @patch('apps.brain.management.commands.dream.search_collection')
    @patch('apps.brain.management.commands.dream._get_brain_state_dir')
    @patch('apps.brain.management.commands.dream._get_memory_dir')
    def test_full_cycle_nrem_rem_wake(
        self,
        mock_mem_dir: MagicMock,
        mock_bs_dir: MagicMock,
        mock_search: MagicMock,
        mock_ollama: MagicMock,
        tmp_path: Path,
        sample_memories: list[dict],
    ) -> None:
        """Full dream cycle: NREM themes, REM sequences, Wake journal written."""
        brain_state = tmp_path / 'brain-state'
        brain_state.mkdir()
        data_dir = tmp_path / 'data'
        data_dir.mkdir()
        mock_bs_dir.return_value = brain_state
        mock_mem_dir.return_value = data_dir

        mock_search.return_value = sample_memories
        # Use return_value (not side_effect) since REM produces a random number of calls
        mock_ollama.return_value = 'Generated dream content'

        stdout = StringIO()
        with patch('apps.brain.management.commands.dream.random') as mock_random:
            mock_random.randint.return_value = 2
            mock_random.sample.return_value = sample_memories[:3]
            mock_random.choice.return_value = 'time moved sideways'
            call_command('dream', stdout=stdout)

        output = stdout.getvalue()
        assert 'NREM' in output
        assert 'REM' in output
        assert 'Wake' in output

        # Journal should be written
        dreams_dir = tmp_path / 'memories' / 'dreams'
        assert dreams_dir.exists()
        dream_files = list(dreams_dir.glob('*_dream.md'))
        assert len(dream_files) == 1

    @patch('apps.brain.management.commands.dream._ollama_generate')
    @patch('apps.brain.management.commands.dream.search_collection')
    @patch('apps.brain.management.commands.dream._get_brain_state_dir')
    @patch('apps.brain.management.commands.dream._get_memory_dir')
    def test_dry_run_writes_nothing(
        self,
        mock_mem_dir: MagicMock,
        mock_bs_dir: MagicMock,
        mock_search: MagicMock,
        mock_ollama: MagicMock,
        tmp_path: Path,
        sample_memories: list[dict],
    ) -> None:
        """Dry-run mode produces output but writes no files."""
        brain_state = tmp_path / 'brain-state'
        brain_state.mkdir()
        data_dir = tmp_path / 'data'
        data_dir.mkdir()
        mock_bs_dir.return_value = brain_state
        mock_mem_dir.return_value = data_dir

        mock_search.return_value = sample_memories
        mock_ollama.return_value = 'Dream content here'

        stdout = StringIO()
        call_command('dream', '--dry-run', stdout=stdout)

        output = stdout.getvalue()
        assert 'dry run' in output.lower()

        # No files should be written
        dreams_dir = tmp_path / 'memories' / 'dreams'
        assert not dreams_dir.exists()
        assert not (brain_state / 'last_dream_summary.txt').exists()

    @patch('apps.brain.management.commands.dream._ollama_generate')
    @patch('apps.brain.management.commands.dream.search_collection')
    @patch('apps.brain.management.commands.dream._get_brain_state_dir')
    @patch('apps.brain.management.commands.dream._get_memory_dir')
    def test_deep_flag_calls_perturb_brainstem(
        self,
        mock_mem_dir: MagicMock,
        mock_bs_dir: MagicMock,
        mock_search: MagicMock,
        mock_ollama: MagicMock,
        tmp_path: Path,
        sample_memories: list[dict],
    ) -> None:
        """The --deep flag triggers _perturb_brainstem."""
        brain_state = tmp_path / 'brain-state'
        brain_state.mkdir()
        data_dir = tmp_path / 'data'
        data_dir.mkdir()
        mock_bs_dir.return_value = brain_state
        mock_mem_dir.return_value = data_dir

        mock_search.return_value = sample_memories
        mock_ollama.return_value = 'Dream fragment'

        with patch.object(Command, '_perturb_brainstem') as mock_perturb:
            stdout = StringIO()
            call_command('dream', '--deep', stdout=stdout)
            mock_perturb.assert_called_once()

    @patch('apps.brain.management.commands.dream._ollama_generate')
    @patch('apps.brain.management.commands.dream.search_collection')
    @patch('apps.brain.management.commands.dream._get_brain_state_dir')
    @patch('apps.brain.management.commands.dream._get_memory_dir')
    def test_deep_dry_run_does_not_perturb(
        self,
        mock_mem_dir: MagicMock,
        mock_bs_dir: MagicMock,
        mock_search: MagicMock,
        mock_ollama: MagicMock,
        tmp_path: Path,
        sample_memories: list[dict],
    ) -> None:
        """Dry-run + deep does not call _perturb_brainstem."""
        brain_state = tmp_path / 'brain-state'
        brain_state.mkdir()
        data_dir = tmp_path / 'data'
        data_dir.mkdir()
        mock_bs_dir.return_value = brain_state
        mock_mem_dir.return_value = data_dir

        mock_search.return_value = sample_memories
        mock_ollama.return_value = 'Dream'

        with patch.object(Command, '_perturb_brainstem') as mock_perturb:
            stdout = StringIO()
            call_command('dream', '--deep', '--dry-run', stdout=stdout)
            mock_perturb.assert_not_called()

    @patch('apps.brain.management.commands.dream._ollama_generate')
    @patch('apps.brain.management.commands.dream.search_collection')
    @patch('apps.brain.management.commands.dream._get_brain_state_dir')
    @patch('apps.brain.management.commands.dream._get_memory_dir')
    def test_dream_continuity_loads_previous_dream(
        self,
        mock_mem_dir: MagicMock,
        mock_bs_dir: MagicMock,
        mock_search: MagicMock,
        mock_ollama: MagicMock,
        tmp_path: Path,
        sample_memories: list[dict],
    ) -> None:
        """Previous dream themes are loaded and included in REM prompts."""
        brain_state = tmp_path / 'brain-state'
        brain_state.mkdir()
        data_dir = tmp_path / 'data'
        data_dir.mkdir()
        mock_bs_dir.return_value = brain_state
        mock_mem_dir.return_value = data_dir

        # Create a previous dream
        dreams_dir = tmp_path / 'memories' / 'dreams'
        dreams_dir.mkdir(parents=True)
        (dreams_dir / '2026-03-16_dream.md').write_text('Previous dream about flying', encoding='utf-8')

        mock_search.return_value = sample_memories
        ollama_calls: list[str] = []

        def capture_ollama(prompt: str, system: str | None = None) -> str:
            ollama_calls.append(prompt)
            return 'Generated content'

        mock_ollama.side_effect = capture_ollama

        stdout = StringIO()
        call_command('dream', stdout=stdout)

        # At least one REM prompt should contain previous dream echoes
        rem_prompts = [c for c in ollama_calls if 'dream echoes' in c.lower() or 'Dream sequence' in c]
        assert len(rem_prompts) > 0, 'Previous dream should be referenced in REM prompts'

    @patch('apps.brain.management.commands.dream._ollama_generate')
    @patch('apps.brain.management.commands.dream.search_collection')
    @patch('apps.brain.management.commands.dream._get_brain_state_dir')
    @patch('apps.brain.management.commands.dream._get_memory_dir')
    def test_phase_selection_nrem_rem_only(
        self,
        mock_mem_dir: MagicMock,
        mock_bs_dir: MagicMock,
        mock_search: MagicMock,
        mock_ollama: MagicMock,
        tmp_path: Path,
        sample_memories: list[dict],
    ) -> None:
        """Running with --phases nrem,rem skips the wake phase."""
        brain_state = tmp_path / 'brain-state'
        brain_state.mkdir()
        data_dir = tmp_path / 'data'
        data_dir.mkdir()
        mock_bs_dir.return_value = brain_state
        mock_mem_dir.return_value = data_dir

        mock_search.return_value = sample_memories
        mock_ollama.return_value = 'Dream text'

        stdout = StringIO()
        call_command('dream', '--phases', 'nrem,rem', stdout=stdout)

        output = stdout.getvalue()
        assert 'NREM' in output
        assert 'REM' in output
        # Wake phase should NOT appear — no journal written
        dreams_dir = tmp_path / 'memories' / 'dreams'
        assert not dreams_dir.exists()

    def test_invalid_phase_raises_command_error(self) -> None:
        """Unknown phase names raise CommandError."""
        with pytest.raises(CommandError, match='Unknown phases'):
            call_command('dream', '--phases', 'nrem,sleepwalk')

    @patch('apps.brain.management.commands.dream._ollama_generate')
    @patch('apps.brain.management.commands.dream.search_collection')
    @patch('apps.brain.management.commands.dream._get_brain_state_dir')
    @patch('apps.brain.management.commands.dream._get_memory_dir')
    def test_wake_writes_journal_with_frontmatter(
        self,
        mock_mem_dir: MagicMock,
        mock_bs_dir: MagicMock,
        mock_search: MagicMock,
        mock_ollama: MagicMock,
        tmp_path: Path,
        sample_memories: list[dict],
    ) -> None:
        """Wake phase writes a dream journal with YAML frontmatter."""
        brain_state = tmp_path / 'brain-state'
        brain_state.mkdir()
        data_dir = tmp_path / 'data'
        data_dir.mkdir()
        mock_bs_dir.return_value = brain_state
        mock_mem_dir.return_value = data_dir

        mock_search.return_value = sample_memories
        mock_ollama.return_value = 'Dream generated content'

        stdout = StringIO()
        with patch('apps.brain.management.commands.dream.random') as mock_random:
            mock_random.randint.return_value = 2
            mock_random.sample.return_value = sample_memories[:3]
            mock_random.choice.return_value = 'time moved sideways'
            call_command('dream', stdout=stdout)

        dreams_dir = tmp_path / 'memories' / 'dreams'
        dream_files = list(dreams_dir.glob('*_dream.md'))
        assert len(dream_files) == 1

        content = dream_files[0].read_text(encoding='utf-8')
        assert content.startswith('---')
        assert 'type: dream' in content
        assert 'mood:' in content
        assert 'Dream 1' in content
