from __future__ import annotations

from fastapi import FastAPI

from agent_service.api.routes import router
from agent_service.config import settings

app = FastAPI(title=settings.app_name)
app.include_router(router)
