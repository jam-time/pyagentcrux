"""Identity admin registrations."""
from django.contrib import admin

from apps.identity.models import Avatar, ImageDescription


class ImageDescriptionInline(admin.StackedInline):
    """Inline for ImageDescription within Avatar."""

    model = ImageDescription
    extra = 0


@admin.register(Avatar)
class AvatarAdmin(admin.ModelAdmin):
    """Admin for Avatar."""

    list_display = ('filename', 'is_active', 'created_at')
    list_filter = ('is_active',)
    search_fields = ('filename', 'description')
    inlines = [ImageDescriptionInline]


@admin.register(ImageDescription)
class ImageDescriptionAdmin(admin.ModelAdmin):
    """Admin for ImageDescription."""

    list_display = ('avatar', 'created_at')
    search_fields = ('description', 'keywords')
