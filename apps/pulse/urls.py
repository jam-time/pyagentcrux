"""Pulse API URL configuration."""
from django.urls import path

from apps.pulse.api.views import ConsoleStateView, MessageListView, PulseStateView, SessionListView

app_name = 'pulse'

urlpatterns = [
    path('state/', PulseStateView.as_view(), name='state'),
    path('messages/', MessageListView.as_view(), name='messages'),
    path('sessions/', SessionListView.as_view(), name='sessions'),
    path('console/', ConsoleStateView.as_view(), name='console'),
]
