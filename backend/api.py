import logging

from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    Request,
    HTTPException
)

from backend.schemas import (
    PredictionRequest,
    PredictionResponse,
    HealthResponse
)

from backend.database import init_db, engine

from backend.task_manager import TaskManager

from backend.task_repository import TaskRepository

from backend.task_routes import router as task_router

from ml.predictor import LatencyPredictor


logger = logging.getLogger(__name__)


def create_app(
    predictor_factory=LatencyPredictor,
    task_manager_factory=TaskManager
):

    @asynccontextmanager
    async def lifespan(app: FastAPI):

        logger.info(
            "Starting Harness Studio API"
        )

        try:

            if task_manager_factory is TaskRepository:

                init_db()

                logger.info(
                    "PostgreSQL initialized"
                )

            app.state.predictor = predictor_factory()

            app.state.task_manager = (
                task_manager_factory()
            )

            logger.info(
                "ML model loaded successfully"
            )

            logger.info(
                "Task manager initialized"
            )

            yield

        finally:

            app.state.predictor = None

            app.state.task_manager = None

            if task_manager_factory is TaskRepository:

                engine.dispose()

            logger.info(
                "Application shutdown"
            )

    app = FastAPI(

        title="Harness Studio API",

        description=(
            "AI Agent Harness with ML-based "
            "execution time prediction"
        ),

        version="0.3.0",

        lifespan=lifespan
    )

    @app.get("/")
    def root():

        return {

            "application": "Harness Studio",

            "version": "0.3.0",

            "documentation": "/docs"
        }

    @app.get(
        "/health",
        response_model=HealthResponse
    )
    def health(request: Request):

        predictor = getattr(
            request.app.state,
            "predictor",
            None
        )

        if predictor is None:

            raise HTTPException(
                status_code=503,
                detail="ML model unavailable"
            )

        return HealthResponse(

            status="healthy",

            service="Harness Studio API",

            model_loaded=True
        )

    @app.get("/model/info")
    def model_info(request: Request):

        predictor = getattr(
            request.app.state,
            "predictor",
            None
        )

        if predictor is None:

            raise HTTPException(
                status_code=503,
                detail="ML model unavailable"
            )

        return predictor.get_model_info()

    @app.post(
        "/predict",
        response_model=PredictionResponse
    )
    def predict(
        payload: PredictionRequest,
        request: Request
    ):

        predictor = getattr(
            request.app.state,
            "predictor",
            None
        )

        if predictor is None:

            raise HTTPException(
                status_code=503,
                detail="ML model unavailable"
            )

        try:

            result = predictor.predict(
                payload.model_dump()
            )

            return PredictionResponse(
                **result.to_dict()
            )

        except ValueError as error:

            raise HTTPException(
                status_code=422,
                detail=str(error)
            ) from error

        except Exception as error:

            logger.exception(
                "Prediction failed"
            )

            raise HTTPException(
                status_code=500,
                detail="Prediction failed"
            ) from error

    app.include_router(task_router)

    return app


app = create_app(
    task_manager_factory=TaskRepository
)