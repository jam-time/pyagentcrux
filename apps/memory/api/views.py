"""DRF views for memory search, collections, and reindexing."""
from __future__ import annotations

import logging

from rest_framework import status
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView

from apps.memory.api.serializers import CollectionSerializer, IndexRequestSerializer, SearchResultSerializer
from apps.memory.indexer import reindex_collection
from apps.memory.models import Collection
from apps.memory.search import search_memories

__all__ = ['CollectionListView', 'IndexView', 'SearchView']

logger = logging.getLogger(__name__)


class SearchView(APIView):
    """GET /api/memory/search/?q=<query>&n=5&collection=<name> -- semantic search."""

    def get(self, request: Request) -> Response:
        """Search memories by semantic similarity.

        Args:
            request: The DRF request. Supports query params:
                q: Search query text (required).
                n: Max results (default 5, max 50).
                collection: Limit to a specific collection name.
                category: Filter by category.

        Returns:
            Response with list of search results.
        """
        query = request.query_params.get('q', '').strip()
        if not query:
            return Response(
                {'error': 'Query parameter "q" is required.'},
                status=status.HTTP_400_BAD_REQUEST,
            )

        n_results = min(int(request.query_params.get('n', 5)), 50)
        collection_name = request.query_params.get('collection')
        category = request.query_params.get('category')

        results = search_memories(
            query=query,
            n_results=n_results,
            collection_name=collection_name,
            category=category,
        )

        serializer = SearchResultSerializer(results, many=True)
        return Response({'results': serializer.data, 'count': len(results)})


class CollectionListView(APIView):
    """GET /api/memory/collections/ -- list all memory collections."""

    def get(self, request: Request) -> Response:
        """Return all memory collections with metadata.

        Args:
            request: The DRF request.

        Returns:
            Response with list of collections.
        """
        collections = Collection.objects.all().order_by('name')
        serializer = CollectionSerializer(collections, many=True)
        return Response({'collections': serializer.data})


class IndexView(APIView):
    """POST /api/memory/index/ -- trigger reindexing."""

    def post(self, request: Request) -> Response:
        """Trigger reindexing of a specific collection or all collections.

        Args:
            request: The DRF request with optional JSON body containing 'collection'.

        Returns:
            Response with indexing statistics.
        """
        serializer = IndexRequestSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        collection_name = serializer.validated_data.get('collection')

        if collection_name:
            try:
                stats = reindex_collection(collection_name)
                return Response({
                    'status': 'complete',
                    'collection': collection_name,
                    'stats': stats,
                })
            except ValueError as e:
                return Response(
                    {'error': str(e)},
                    status=status.HTTP_404_NOT_FOUND,
                )

        all_stats: dict[str, dict] = {}
        for col in Collection.objects.all():
            try:
                all_stats[col.name] = reindex_collection(col.name)
            except ValueError:
                logger.warning('Skipping non-existent collection: %s', col.name)

        return Response({
            'status': 'complete',
            'collections': all_stats,
        })
