"""Memory API URL configuration."""
from django.urls import path

from apps.memory.api.views import CollectionListView, IndexView, SearchView

app_name = 'memory'

urlpatterns = [
    path('search/', SearchView.as_view(), name='search'),
    path('collections/', CollectionListView.as_view(), name='collections'),
    path('index/', IndexView.as_view(), name='index'),
]
