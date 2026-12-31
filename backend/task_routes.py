import logging

from fastapi import (
    APIRouter,
    Request,
    BackgroundTasks,
    HTTPException
)

from backend.task_manager import TaskStatus

from backend.task_schemas import (
    TaskRequest,
    TaskResponse,
    TaskResultResponse
)

from backend.task_executor import execute_task


logger = logging.getLogger(__name__)


router = APIRouter(

    prefix="/tasks",

    tags=["Agent Tasks"]
)


def find_task(manager, task_id):

    try:

        return manager.get_task(task_id)

    except KeyError as error:

        raise HTTPException(

            status_code=404,

            detail="Task not found"

        ) from error


@router.post(
    "",
    response_model=TaskResponse,
    status_code=202
)
def submit_task(
    payload: TaskRequest,
    request: Request,
    background_tasks: BackgroundTasks
):

    predictor = request.app.state.predictor

    manager = request.app.state.task_manager

    try:

        prediction = predictor.predict(

            payload.prediction_features()
        )

    except ValueError as error:

        raise HTTPException(

            status_code=422,

            detail=str(error)

        ) from error

    except Exception as error:

        logger.exception("Task prediction failed")

        raise HTTPException(

            status_code=500,

            detail="Task prediction failed"

        ) from error

    task = manager.create_task(

        prompt=payload.prompt,

        task_type=payload.task_type,

        model_name=payload.model_name,

        predicted_execution_time_ms=(
            prediction.predicted_execution_time_ms
        ),

        predictor_model_name=prediction.model_name,

        predictor_model_version=prediction.model_version
    )

    background_tasks.add_task(

        execute_task,

        task.task_id,

        payload,

        manager
    )

    return TaskResponse(
        **task.to_dict()
    )


@router.get(
    "",
    response_model=list[TaskResponse]
)
def list_tasks(request: Request):

    manager = request.app.state.task_manager

    tasks = manager.list_tasks()

    return [

        TaskResponse(**task.to_dict())

        for task in tasks
    ]


@router.get(
    "/{task_id}",
    response_model=TaskResponse
)
def get_task(
    task_id: str,
    request: Request
):

    manager = request.app.state.task_manager

    task = find_task(
        manager,
        task_id
    )

    return TaskResponse(
        **task.to_dict()
    )


@router.get(
    "/{task_id}/result",
    response_model=TaskResultResponse
)
def get_task_result(
    task_id: str,
    request: Request
):

    manager = request.app.state.task_manager

    task = find_task(
        manager,
        task_id
    )

    if task.status != TaskStatus.COMPLETED:

        raise HTTPException(

            status_code=409,

            detail=(
                f"Task result unavailable. "
                f"Current status: {task.status.value}"
            )
        )

    return TaskResultResponse(

        task_id=task.task_id,

        status=task.status.value,

        result=task.result,

        predicted_execution_time_ms=(
            task.predicted_execution_time_ms
        ),

        actual_execution_time_ms=(
            task.actual_execution_time_ms
        ),

        prediction_error_ms=(
            task.prediction_error_ms
        )
    )


@router.get("/{task_id}/trace")
def get_task_trace(
    task_id: str,
    request: Request
):

    manager = request.app.state.task_manager

    task = find_task(
        manager,
        task_id
    )

    trace = task.trace

    return {

        "task_id": task_id,

        "status": task.status.value,

        "event_count": len(trace),

        "events": trace
    }