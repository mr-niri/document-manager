from fastapi import APIRouter

from document_manager import endpoint

router = APIRouter()
router.include_router(endpoint.router, prefix="/api", tags=["api"])
