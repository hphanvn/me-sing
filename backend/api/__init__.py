"""Single Front Door exports for VocalStudio FastAPI routers."""

from backend.api.jobs import router as jobs_router
from backend.api.karaoke import router as karaoke_router
from backend.api.projects import router as projects_router
from backend.api.studio import router as studio_router
from backend.api.voices import router as voices_router

__all__ = ["jobs_router", "karaoke_router", "projects_router", "studio_router", "voices_router"]
