"""Root URL configuration for pyagentcrux."""
from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/brain/', include('apps.brain.urls', namespace='brain')),
    path('api/memory/', include('apps.memory.urls', namespace='memory')),
    path('api/pulse/', include('apps.pulse.urls', namespace='pulse')),
    path('api/sms/', include('apps.sms.urls', namespace='sms')),
    path('', include('apps.dashboard.urls', namespace='dashboard')),
]
