"""Pulse admin registrations."""
from django.contrib import admin

from apps.pulse.models import ConsoleState, Message, PulseState, Session


@admin.register(PulseState)
class PulseStateAdmin(admin.ModelAdmin):
    """Admin for PulseState."""

    list_display = ('mode', 'is_running', 'pid', 'session_count', 'last_session_start')
    list_filter = ('is_running', 'mode')


@admin.register(Message)
class MessageAdmin(admin.ModelAdmin):
    """Admin for Message."""

    list_display = ('direction', 'text_preview', 'sender', 'processed', 'created_at')
    list_filter = ('direction', 'processed')
    search_fields = ('text', 'sender')
    readonly_fields = ('created_at', 'updated_at')

    @admin.display(description='Text')
    def text_preview(self, obj: Message) -> str:
        return obj.text[:120]


@admin.register(ConsoleState)
class ConsoleStateAdmin(admin.ModelAdmin):
    """Admin for ConsoleState."""

    list_display = ('is_active', 'last_activity')


@admin.register(Session)
class SessionAdmin(admin.ModelAdmin):
    """Admin for Session."""

    list_display = ('session_type', 'model', 'started_at', 'ended_at', 'token_count')
    list_filter = ('session_type', 'model')
    readonly_fields = ('created_at', 'updated_at')
