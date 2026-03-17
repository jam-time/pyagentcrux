"""Tests for apps.dashboard.models -- DashboardPreferences singleton."""
from __future__ import annotations

import pytest

from apps.dashboard.models import (
    DEFAULT_THEME,
    DEFAULT_WIDGET_ORDER,
    DEFAULT_WIDGET_VISIBILITY,
    DashboardPreferences,
)


@pytest.mark.django_db
class TestDashboardPreferences:
    """Tests for DashboardPreferences singleton model."""

    def test_load_creates_singleton(self) -> None:
        prefs = DashboardPreferences.load()
        assert prefs.pk == 1
        assert prefs.theme == DEFAULT_THEME
        assert prefs.widget_order == DEFAULT_WIDGET_ORDER
        assert prefs.widget_visibility == DEFAULT_WIDGET_VISIBILITY

    def test_load_returns_existing(self) -> None:
        prefs1 = DashboardPreferences.load()
        prefs1.title = 'custom title'
        prefs1.save()

        prefs2 = DashboardPreferences.load()
        assert prefs2.title == 'custom title'
        assert prefs2.pk == 1

    def test_save_enforces_pk_1(self) -> None:
        prefs = DashboardPreferences(pk=99, title='test')
        prefs.save()
        assert prefs.pk == 1

    def test_save_fills_empty_theme(self) -> None:
        prefs = DashboardPreferences(theme={})
        prefs.save()
        assert prefs.theme == DEFAULT_THEME

    def test_save_fills_empty_widget_order(self) -> None:
        prefs = DashboardPreferences(widget_order=[])
        prefs.save()
        assert prefs.widget_order == DEFAULT_WIDGET_ORDER

    def test_save_fills_empty_visibility(self) -> None:
        prefs = DashboardPreferences(widget_visibility={})
        prefs.save()
        assert prefs.widget_visibility == DEFAULT_WIDGET_VISIBILITY

    def test_save_preserves_existing_theme(self) -> None:
        custom_theme = {'accent': '#ff0000', 'background': '#000'}
        prefs = DashboardPreferences(theme=custom_theme)
        prefs.save()
        assert prefs.theme == custom_theme

    def test_str(self) -> None:
        prefs = DashboardPreferences.load()
        assert 'pk=1' in str(prefs)

    def test_default_polling_interval(self) -> None:
        prefs = DashboardPreferences.load()
        assert prefs.polling_interval == 5
