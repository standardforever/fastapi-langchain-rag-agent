from fastapi import APIRouter, Depends, Security
from models.heartbeat_models import HeartbeatModel
from utils.heartbeat import get_heartbeat
from utils.logging import setup_logger

logger = setup_logger(__name__)



router = APIRouter(
	prefix="/upload",
	tags=["Upload Documents"]
)



@router.get("/healthz", response_model=HeartbeatModel)
async def auth_healthz():
	heartbeat = await get_heartbeat()
	return heartbeat
