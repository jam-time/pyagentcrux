"""Brain admin registrations."""
from django.contrib import admin

from apps.brain.models import BrainMode, BusMessage, Escalation, RegionState


@admin.register(BrainMode)
class BrainModeAdmin(admin.ModelAdmin):
    """Admin for BrainMode."""

    list_display = ('mode', 'is_current', 'created_at')
    list_filter = ('is_current', 'mode')


@admin.register(BusMessage)
class BusMessageAdmin(admin.ModelAdmin):
    """Admin for BusMessage."""

    list_display = ('region', 'content_preview', 'escalation_score', 'timestamp')
    list_filter = ('region',)
    search_fields = ('content', 'region')
    readonly_fields = ('created_at', 'updated_at')

    @admin.display(description='Content')
    def content_preview(self, obj: BusMessage) -> str:
        return obj.content[:120]


@admin.register(RegionState)
class RegionStateAdmin(admin.ModelAdmin):
    """Admin for RegionState."""

    list_display = ('region', 'is_healthy', 'tick_count', 'error_count', 'last_tick')
    list_filter = ('is_healthy',)
    search_fields = ('region',)


@admin.register(Escalation)
class EscalationAdmin(admin.ModelAdmin):
    """Admin for Escalation."""

    list_display = ('triggered_by', 'escalation_score', 'consumed', 'created_at')
    list_filter = ('consumed', 'triggered_by')
    search_fields = ('context_summary',)
    readonly_fields = ('created_at', 'updated_at')
