"""Dashboard URL configuration."""
from django.urls import path

from apps.dashboard.api_views import api_chat_history, api_chat_send, api_outbox_send, api_voice_tts
from apps.dashboard.gallery_views import (
    api_avatar,
    api_avatar_for_widget,
    api_gallery,
    api_gallery_image,
    api_gallery_upload,
    serve_avatar_image,
)
from apps.dashboard.views import (
    CallView,
    ChatView,
    DashboardView,
    EcosystemView,
    GalleryView,
    ProjectsView,
    RegionDetailView,
    TimelineView,
    api_brain_state,
    api_conversation,
    api_dashboard_settings,
    api_escalations,
    api_messages,
    api_pulse_state,
    api_sessions,
    api_sms,
    api_timeline_activity,
    api_timeline_emotional,
    serve_project,
)

app_name = 'dashboard'

urlpatterns = [
    path('', DashboardView.as_view(), name='index'),
    # Navigation pages
    path('call/', CallView.as_view(), name='call'),
    path('chat/', ChatView.as_view(), name='chat'),
    path('ecosystem/', EcosystemView.as_view(), name='ecosystem'),
    path('timeline/', TimelineView.as_view(), name='timeline'),
    path('gallery/', GalleryView.as_view(), name='gallery'),
    path('projects/', ProjectsView.as_view(), name='projects'),
    path('projects/<str:filename>', serve_project, name='serve-project'),
    path('regions/<str:region_name>/', RegionDetailView.as_view(), name='region-detail'),
    # Lightweight JSON endpoints for dashboard polling (no DRF overhead)
    path('api/dashboard/brain/', api_brain_state, name='api-brain'),
    path('api/dashboard/conversation/', api_conversation, name='api-conversation'),
    path('api/dashboard/messages/', api_messages, name='api-messages'),
    path('api/dashboard/escalations/', api_escalations, name='api-escalations'),
    path('api/dashboard/pulse/', api_pulse_state, name='api-pulse'),
    path('api/dashboard/sms/', api_sms, name='api-sms'),
    path('api/dashboard/sessions/', api_sessions, name='api-sessions'),
    path('api/dashboard/avatar/', api_avatar, name='api-avatar'),
    path('api/dashboard/avatar/widget/', api_avatar_for_widget, name='api-avatar-widget'),
    path('api/dashboard/settings/', api_dashboard_settings, name='api-settings'),
    path('api/dashboard/timeline/emotional/', api_timeline_emotional, name='api-timeline-emotional'),
    path('api/dashboard/timeline/activity/', api_timeline_activity, name='api-timeline-activity'),
    path('api/dashboard/gallery/', api_gallery, name='api-gallery'),
    path('api/dashboard/gallery/image/', api_gallery_image, name='api-gallery-image'),
    path('api/dashboard/gallery/upload/', api_gallery_upload, name='api-gallery-upload'),
    # Chat & voice API
    path('api/chat/send/', api_chat_send, name='api-chat-send'),
    path('api/chat/history/', api_chat_history, name='api-chat-history'),
    path('api/outbox/send/', api_outbox_send, name='api-outbox-send'),
    path('api/voice/tts/', api_voice_tts, name='api-voice-tts'),
    # Avatar image serving
    path('avatar/<path:filename>', serve_avatar_image, name='avatar-image'),
]
