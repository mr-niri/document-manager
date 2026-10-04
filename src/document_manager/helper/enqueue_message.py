from document_manager import repository
from document_manager.models import ChatMessageCreate


def enqueue_message(background_task, db, session_id, role, content):
    background_task.add_task(
        repository.add_message,
        db,
        ChatMessageCreate(session_id=session_id, role=role, content=content),
    )
