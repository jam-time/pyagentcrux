"""SMS admin registrations."""
from django.contrib import admin

from apps.sms.models import GatewayConfig, SMSMessage


@admin.register(GatewayConfig)
class GatewayConfigAdmin(admin.ModelAdmin):
    """Admin for GatewayConfig."""

    list_display = ('name', 'carrier_gateway', 'recipient_phone', 'is_active')
    list_filter = ('is_active',)


@admin.register(SMSMessage)
class SMSMessageAdmin(admin.ModelAdmin):
    """Admin for SMSMessage."""

    list_display = ('direction', 'text_preview', 'gateway', 'delivered', 'sent_at')
    list_filter = ('direction', 'delivered', 'gateway')
    search_fields = ('text',)
    readonly_fields = ('created_at', 'updated_at')

    @admin.display(description='Text')
    def text_preview(self, obj: SMSMessage) -> str:
        return obj.text[:120]
