from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from middlewares.logger_middleware import LoggingMiddleware
from middlewares.trace_id_middleware import TraceIDMiddleware
from api.v1.routes.upload_router import router as upload_router



app = FastAPI(
    title="RAG Agent API",
    version="1.0.0"
)


# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#Added logging middleware
app.add_middleware(LoggingMiddleware)

#Trace ID middleware
app.add_middleware(TraceIDMiddleware)

app.include_router(upload_router)


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "api"}

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", reload=True)