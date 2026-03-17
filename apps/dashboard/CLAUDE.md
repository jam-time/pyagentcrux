# Dashboard App

Widget-based real-time dashboard with WebSocket support.

## Key Files
- registry.py — Widget registration system (WidgetDefinition dataclass)
- views.py — DashboardView + JSON polling endpoints
- consumers.py — WebSocket consumer for push updates
- templates/dashboard/index.html — Main dashboard (dark theme, CSS Grid)

## Widget System
Apps register widgets via AppConfig.ready():
    register_widget(WidgetDefinition(name='my_widget', template='...', app_label='...'))

## Polling
Dashboard polls /api/dashboard/* endpoints every 5 seconds.
WebSocket at ws/dashboard/ for future push updates.
