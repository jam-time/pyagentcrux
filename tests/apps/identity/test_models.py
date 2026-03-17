"""Tests for apps.identity.models -- Avatar and ImageDescription models."""
from __future__ import annotations

import pytest

from apps.identity.models import Avatar, ImageDescription


@pytest.mark.django_db
class TestAvatar:
    """Tests for Avatar model."""

    def test_create_avatar(self) -> None:
        avatar = Avatar.objects.create(
            filename='cheerful_sunny.png',
            description='A cheerful sunny avatar',
            tags=['happy', 'bright'],
        )
        assert avatar.filename == 'cheerful_sunny.png'
        assert avatar.is_active is True
        assert avatar.tags == ['happy', 'bright']

    def test_str(self) -> None:
        avatar = Avatar(filename='test.png')
        assert str(avatar) == 'test.png'

    def test_default_tags_empty_list(self) -> None:
        avatar = Avatar.objects.create(filename='x.png')
        assert avatar.tags == []

    def test_thumbnail_path_blank(self) -> None:
        avatar = Avatar.objects.create(filename='x.png')
        assert avatar.thumbnail_path == ''


@pytest.mark.django_db
class TestImageDescription:
    """Tests for ImageDescription model."""

    def test_create_with_avatar(self) -> None:
        avatar = Avatar.objects.create(filename='test.png')
        desc = ImageDescription.objects.create(
            avatar=avatar,
            description='A warm gentle expression',
            keywords=['warm', 'gentle'],
        )
        assert desc.avatar == avatar
        assert desc.keywords == ['warm', 'gentle']

    def test_str(self) -> None:
        avatar = Avatar(filename='hello.png')
        desc = ImageDescription(avatar=avatar, description='test')
        assert 'hello.png' in str(desc)

    def test_one_to_one_relationship(self) -> None:
        avatar = Avatar.objects.create(filename='unique.png')
        ImageDescription.objects.create(avatar=avatar, description='desc', keywords=[])
        assert avatar.ai_description.description == 'desc'
