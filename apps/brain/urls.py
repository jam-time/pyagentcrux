"""Brain API URL configuration."""
from django.urls import path

from apps.brain.api.controller_views import ControllerTriggerView, CustomPromptView, HubitatEventView
from apps.brain.api.views import (
    BrainStateView,
    BusMessagesView,
    ContinuousToggleView,
    EscalationsView,
    ModeSwitchView,
    RegionsView,
)

app_name = 'brain'

urlpatterns = [
    path('state/', BrainStateView.as_view(), name='state'),
    path('messages/', BusMessagesView.as_view(), name='messages'),
    path('escalations/', EscalationsView.as_view(), name='escalations'),
    path('mode/', ModeSwitchView.as_view(), name='mode'),
    path('regions/', RegionsView.as_view(), name='regions'),
    path('continuous/', ContinuousToggleView.as_view(), name='continuous'),
    # Controller triggers (generic endpoints from config)
    path('trigger/prompt', CustomPromptView.as_view(), name='custom_prompt'),
    path('trigger/<slug:name>', ControllerTriggerView.as_view(), name='controller_trigger'),
    # Hubitat webhooks (matches against controllers with source: hubitat)
    path('hubitat/event', HubitatEventView.as_view(), name='hubitat_event'),
]
