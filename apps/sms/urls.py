"""SMS API URL configuration."""
from django.urls import path

from apps.sms.views import SendCallLinkView, SendSMSView, SMSMessageListView

app_name = 'sms'

urlpatterns = [
    path('send/', SendSMSView.as_view(), name='send'),
    path('call/', SendCallLinkView.as_view(), name='call'),
    path('messages/', SMSMessageListView.as_view(), name='messages'),
]
