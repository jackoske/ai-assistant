
import asyncio
import logging
import os
from aiohttp import web
import aiohttp_jinja2
import jinja2
from datetime import datetime

logger = logging.getLogger(__name__)

class DashboardApp:
    def __init__(self, log_handler, port: int = 8080):
        self.log_handler = log_handler
        self.port = port
        self.app = web.Application()
        self.setup_routes()
        self.setup_templates()
        self.runner = None
        self.site = None

    def setup_templates(self):
        """Setup Jinja2 templates."""
        template_path = os.path.join(os.path.dirname(__file__), 'templates')
        if not os.path.isdir(template_path):
            logger.warning(f"Dashboard templates directory not found: {template_path}")
            os.makedirs(template_path, exist_ok=True)
        aiohttp_jinja2.setup(self.app, loader=jinja2.FileSystemLoader(template_path))

    def setup_routes(self):
        """Define web routes."""
        self.app.router.add_get('/', self.handle_index)
        self.app.router.add_get('/api/logs', self.handle_logs)
        self.app.router.add_get('/api/stats', self.handle_stats)

    @aiohttp_jinja2.template('index.html')
    async def handle_index(self, request):
        """Render the main dashboard page."""
        return {
            'title': 'Telegram AI Bot Dashboard',
            'stats': self.log_handler.get_stats()
        }

    async def handle_logs(self, request):
        """Return recent logs as JSON."""
        return web.json_response(self.log_handler.get_logs())

    async def handle_stats(self, request):
        """Return stats as JSON."""
        return web.json_response(self.log_handler.get_stats())

    async def start(self):
        """Start the web server."""
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        try:
            self.site = web.TCPSite(self.runner, '0.0.0.0', self.port)
            await self.site.start()
            logger.info(f"Dashboard started at http://localhost:{self.port}")
        except OSError as e:
            logger.warning(f"Dashboard failed to start on port {self.port}: {e}")
            self.site = None

    async def stop(self):
        """Stop the web server."""
        if self.site:
            await self.site.stop()
        if self.runner:
            await self.runner.cleanup()
        logger.info("Dashboard stopped")
