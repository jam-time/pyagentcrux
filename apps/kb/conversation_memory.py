"""Conversation memory: extract, compress, and search conversation history in ChromaDB.

Stores conversation sessions as enriched elementary discourse units (EDUs) and
multi-layer summaries (session, weekly, monthly) for semantic retrieval.
Uses Claude Haiku for extraction; falls back to simple chunking if the API is unavailable.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime, timezone

import chromadb

from apps.kb.constants import CONVERSATION_EDUS_COLLECTION, CONVERSATION_SUMMARIES_COLLECTION
from apps.kb.indexer import _batch_upsert, get_chroma_client, get_embedding_function

__all__ = ['ConversationMemory']

logger = logging.getLogger(__name__)

# -- Constants --
HAIKU_MODEL = 'claude-haiku-4-5-20251001'
MAX_SESSION_CHARS = 100_000
MAX_EXTRACTION_TOKENS = 4096
FALLBACK_CHUNK_WORDS = 300

def _names() -> tuple[str, str]:
    """Return (agent_name, operator_name) from config."""
    from apps.core import agent_config
    return (
        agent_config.get('agent_name', 'Agent'),
        agent_config.get('operator_name', 'Operator'),
    )


def _edu_extraction_prompt() -> str:
    agent, operator = _names()
    return (
        'You are a memory compression system. Extract enriched elementary discourse units (EDUs) '
        f'from the following conversation between {operator} and {agent}.\n\n'
        'Rules:\n'
        f'- Each EDU must be self-contained: spell out "{operator}" and "{agent}" instead of pronouns.\n'
        '- Include temporal context when relevant (dates, times, "during the debugging session").\n'
        '- Each EDU should be 1-2 sentences max.\n'
        '- Group EDUs by topic segment.\n'
        '- Also produce a 2-4 sentence narrative session summary.\n\n'
        'Return ONLY valid JSON in this exact format:\n'
        '{\n'
        '    "topics": [\n'
        '        {"topic": "short-label", "edus": ["EDU 1...", "EDU 2..."]}\n'
        '    ],\n'
        '    "session_summary": "2-4 sentence narrative paragraph..."\n'
        '}\n\n'
        'Conversation:\n'
    )


def _weekly_digest_prompt() -> str:
    agent, operator = _names()
    return (
        'You are a memory compression system. Given the following session summaries from one week '
        f'of conversations between {operator} and {agent}, produce a cohesive weekly narrative digest.\n\n'
        'The digest should:\n'
        '- Be 3-6 sentences.\n'
        '- Capture the major themes, developments, and emotional arc of the week.\n'
        f'- Use "{operator}" and "{agent}" by name, not pronouns.\n'
        '- Note any significant project milestones, relationship moments, or new discoveries.\n\n'
        'Return ONLY the narrative text (no JSON, no headers).\n\n'
        'Session summaries:\n'
    )


class ConversationMemory:
    """Manages conversation history as compressed, searchable memory in ChromaDB.

    Two collections:
    - EDUs: Atomic propositions extracted from conversations, grouped by topic.
    - Summaries: Session summaries plus weekly/monthly digests.
    """

    def __init__(self, client: chromadb.ClientAPI, embedding_fn: chromadb.EmbeddingFunction) -> None:
        self._client = client
        self._ef = embedding_fn
        self._edu_collection = client.get_or_create_collection(
            name=CONVERSATION_EDUS_COLLECTION,
            embedding_function=embedding_fn,
        )
        self._summary_collection = client.get_or_create_collection(
            name=CONVERSATION_SUMMARIES_COLLECTION,
            embedding_function=embedding_fn,
        )
        self._anthropic = None

    @property
    def anthropic(self):  # noqa: ANN201
        """Lazy-load the Anthropic client. Returns None if unavailable."""
        if self._anthropic is None:
            try:
                from anthropic import Anthropic
                self._anthropic = Anthropic()
            except ImportError:
                logger.warning('anthropic package not installed -- API extraction disabled')
                return None
            except Exception as e:
                logger.warning('Failed to initialize Anthropic client: %s', e)
                return None
        return self._anthropic

    def ingest_session(
        self,
        session_text: str,
        session_id: str | None = None,
        session_type: str = 'interactive',
    ) -> dict:
        """Process a raw conversation session into EDUs and a summary.

        Uses Claude Haiku to extract atomic propositions grouped by topic and
        generate a session summary. Falls back to simple chunking if the API
        is unavailable.
        """
        if not session_text.strip():
            return {'error': 'Empty session text', 'edu_count': 0, 'summary_stored': False}

        now = datetime.now(tz=timezone.utc)
        if not session_id:
            session_id = now.strftime('%Y-%m-%d_%H%M')

        week = _iso_week(now)
        month = now.strftime('%Y-%m')
        timestamp = now.isoformat(timespec='seconds')

        truncated = session_text[:MAX_SESSION_CHARS]

        extraction = self._extract_with_api(truncated)
        if extraction is not None:
            method = 'api'
        else:
            logger.info('API extraction failed, using fallback chunker')
            extraction = self._fallback_extraction(truncated)
            method = 'fallback'

        topics = extraction.get('topics', [])
        session_summary = extraction.get('session_summary', '')

        # -- Store EDUs --
        edu_ids: list[str] = []
        edu_docs: list[str] = []
        edu_metas: list[dict] = []

        for topic_group in topics:
            topic_label = topic_group.get('topic', 'general')
            for edu_text in topic_group.get('edus', []):
                edu_id = f'{session_id}_{uuid.uuid4().hex[:8]}'
                edu_ids.append(edu_id)
                edu_docs.append(edu_text)
                edu_metas.append({
                    'session_id': session_id,
                    'session_type': session_type,
                    'topic': topic_label,
                    'layer': 'edu',
                    'week': week,
                    'month': month,
                    'timestamp': timestamp,
                })

        if edu_ids:
            _batch_upsert(self._edu_collection, edu_ids, edu_docs, edu_metas)
            logger.info('Stored %d EDUs for session %s', len(edu_ids), session_id)

        # -- Store session summary --
        summary_stored = False
        if session_summary:
            summary_id = f'session_{session_id}'
            self._summary_collection.upsert(
                ids=[summary_id],
                documents=[session_summary],
                metadatas=[{
                    'session_id': session_id,
                    'session_type': session_type,
                    'layer': 'session',
                    'week': week,
                    'month': month,
                    'timestamp': timestamp,
                }],
            )
            summary_stored = True
            logger.info('Stored session summary for %s', session_id)

        return {
            'session_id': session_id,
            'edu_count': len(edu_ids),
            'summary_stored': summary_stored,
            'method': method,
        }

    def search(
        self,
        query: str,
        n_results: int = 10,
        layer: str | None = None,
        since: str | None = None,
    ) -> dict:
        """Search across EDUs and summaries by semantic similarity."""
        results: list[dict] = []

        collections_to_search: list[tuple[str, chromadb.Collection]] = []
        if layer in (None, 'edu'):
            collections_to_search.append(('edu', self._edu_collection))
        if layer in (None, 'session', 'weekly', 'monthly'):
            collections_to_search.append(('summary', self._summary_collection))

        for col_type, collection in collections_to_search:
            if collection.count() == 0:
                continue

            where_filter = _build_where_filter(
                layer if col_type == 'summary' else ('edu' if layer == 'edu' else None),
                since,
            )

            actual_n = min(n_results, collection.count())
            query_args: dict = {
                'query_texts': [query],
                'n_results': actual_n,
            }
            if where_filter:
                query_args['where'] = where_filter

            try:
                raw = collection.query(**query_args)
            except Exception as e:
                logger.warning('Search failed on %s: %s', col_type, e)
                continue

            if raw['documents'] and raw['metadatas'] and raw['distances']:
                for doc, meta, dist in zip(
                    raw['documents'][0],
                    raw['metadatas'][0],
                    raw['distances'][0],
                ):
                    results.append({
                        'text': doc,
                        'layer': meta.get('layer', col_type),
                        'session_id': meta.get('session_id', ''),
                        'topic': meta.get('topic', ''),
                        'timestamp': meta.get('timestamp', ''),
                        'score': round(1.0 - dist, 4),
                    })

        results.sort(key=lambda r: r['score'], reverse=True)
        return {'results': results[:n_results]}

    def get_recent_context(self, n_sessions: int = 5) -> str:
        """Get compressed recent conversation context (~2k tokens)."""
        if self._summary_collection.count() == 0:
            return '(No conversation history stored yet.)'

        try:
            all_sessions = self._summary_collection.get(
                where={'layer': 'session'},
                include=['documents', 'metadatas'],
            )
        except Exception as e:
            logger.warning('Failed to fetch session summaries: %s', e)
            return '(Error retrieving conversation history.)'

        if not all_sessions['documents']:
            return '(No session summaries stored yet.)'

        paired = list(zip(all_sessions['documents'], all_sessions['metadatas']))
        paired.sort(key=lambda p: p[1].get('timestamp', ''), reverse=True)
        recent = paired[:n_sessions]

        parts: list[str] = ['## Recent Conversation Context\n']

        for doc, meta in reversed(recent):
            session_id = meta.get('session_id', 'unknown')
            session_type = meta.get('session_type', '')
            ts = meta.get('timestamp', '')
            date_part = ts[:10] if ts else session_id[:10]
            parts.append(f'**{date_part}** ({session_type}): {doc}\n')

        week = _iso_week(datetime.now(tz=timezone.utc))
        try:
            weekly = self._summary_collection.get(
                where={'$and': [{'layer': 'weekly'}, {'week': week}]},
                include=['documents'],
            )
            if weekly['documents']:
                parts.append(f'\n## This Week ({week})\n')
                parts.append(weekly['documents'][0])
        except Exception as e:
            logger.debug('Weekly digest lookup failed for %s: %s', week, e)

        return '\n'.join(parts)

    def generate_weekly_digest(self, week: str | None = None) -> str:
        """Aggregate session summaries into a weekly narrative digest."""
        if not week:
            week = _iso_week(datetime.now(tz=timezone.utc))

        try:
            week_sessions = self._summary_collection.get(
                where={'$and': [{'layer': 'session'}, {'week': week}]},
                include=['documents', 'metadatas'],
            )
        except Exception as e:
            logger.warning('Failed to fetch weekly sessions for %s: %s', week, e)
            return f'(Error fetching sessions for week {week}.)'

        if not week_sessions['documents']:
            return f'(No sessions found for week {week}.)'

        paired = list(zip(week_sessions['documents'], week_sessions['metadatas']))
        paired.sort(key=lambda p: p[1].get('timestamp', ''))

        summaries_text = '\n'.join(
            f'- [{meta.get("session_id", "?")}] {doc}'
            for doc, meta in paired
        )

        digest = self._generate_digest_with_api(summaries_text)
        if digest is None:
            digest = f'Week {week}: ' + ' '.join(doc for doc, _ in paired)
            if len(digest) > 1000:
                digest = digest[:997] + '...'

        digest_id = f'weekly_{week}'
        now = datetime.now(tz=timezone.utc)
        self._summary_collection.upsert(
            ids=[digest_id],
            documents=[digest],
            metadatas=[{
                'session_id': '',
                'layer': 'weekly',
                'week': week,
                'month': now.strftime('%Y-%m'),
                'timestamp': now.isoformat(timespec='seconds'),
            }],
        )
        logger.info('Stored weekly digest for %s', week)

        return digest

    # ---------------------------------------------------------------------------
    # Private: API-based extraction
    # ---------------------------------------------------------------------------

    def _extract_with_api(self, session_text: str) -> dict | None:
        """Extract EDUs and summary using Claude Haiku."""
        client = self.anthropic
        if client is None:
            return None

        prompt = _edu_extraction_prompt() + session_text

        try:
            response = client.messages.create(
                model=HAIKU_MODEL,
                max_tokens=MAX_EXTRACTION_TOKENS,
                messages=[{'role': 'user', 'content': prompt}],
            )
        except Exception as e:
            logger.warning('Anthropic API call failed: %s', e)
            return None

        raw_text = response.content[0].text if response.content else ''
        return _parse_extraction_json(raw_text)

    def _generate_digest_with_api(self, summaries_text: str) -> str | None:
        """Generate a weekly digest using Claude Haiku."""
        client = self.anthropic
        if client is None:
            return None

        prompt = _weekly_digest_prompt() + summaries_text

        try:
            response = client.messages.create(
                model=HAIKU_MODEL,
                max_tokens=1024,
                messages=[{'role': 'user', 'content': prompt}],
            )
        except Exception as e:
            logger.warning('Anthropic API call for weekly digest failed: %s', e)
            return None

        return response.content[0].text.strip() if response.content else None

    # ---------------------------------------------------------------------------
    # Private: Fallback extraction (no API)
    # ---------------------------------------------------------------------------

    @staticmethod
    def _fallback_extraction(session_text: str) -> dict:
        """Simple chunking fallback when the API is unavailable."""
        words = session_text.split()
        chunks: list[str] = []

        for i in range(0, len(words), FALLBACK_CHUNK_WORDS):
            chunk = ' '.join(words[i:i + FALLBACK_CHUNK_WORDS])
            if chunk.strip():
                chunks.append(chunk.strip())

        summary = session_text[:500].strip()
        if len(session_text) > 500:
            summary += '...'

        return {
            'topics': [{'topic': 'general', 'edus': chunks}],
            'session_summary': summary,
        }


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _iso_week(dt: datetime) -> str:
    """Format a datetime as an ISO week string like '2026-W09'."""
    iso_year, iso_week_num, _ = dt.isocalendar()
    return f'{iso_year}-W{iso_week_num:02d}'


def _parse_extraction_json(raw_text: str) -> dict | None:
    """Parse the JSON response from the EDU extraction prompt."""
    cleaned = raw_text.strip()
    if cleaned.startswith('```'):
        cleaned = re.sub(r'^```(?:json)?\s*\n?', '', cleaned)
        cleaned = re.sub(r'\n?```\s*$', '', cleaned)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        cleaned = re.sub(r',\s*([}\]])', r'\1', cleaned)
        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.warning('Failed to parse extraction JSON: %s', e)
            return None

    if not isinstance(data, dict):
        logger.warning('Extraction response is not a dict')
        return None

    if 'topics' not in data or 'session_summary' not in data:
        logger.warning('Extraction response missing required keys')
        return None

    return data


def _build_where_filter(layer: str | None, since: str | None) -> dict | None:
    """Build a ChromaDB where filter from optional layer and date constraints."""
    conditions: list[dict] = []

    if layer:
        conditions.append({'layer': layer})

    if since:
        conditions.append({'timestamp': {'$gte': since}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {'$and': conditions}
