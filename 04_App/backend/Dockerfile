# 1. Start from the official Python image used in the project.
FROM python:3.12-slim

# 2. The build context is the project root. Keep the repository paths because
#    predictor.py and rag.py find artifacts and documents relative to this file.
WORKDIR /project/04_App/backend

# 3. Install the packages first so Docker can reuse this layer.
COPY 04_App/requirements-pilot.txt ../requirements-pilot.txt
COPY 04_App/backend/requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# 4. Copy the backend code, trained model files and RAG documents.
COPY 04_App/backend/*.py ./
COPY 04_App/artifacts/ ../artifacts/
COPY 02_Documents/knowledge_base/ /project/02_Documents/knowledge_base/
COPY 02_Documents/sources.json /project/02_Documents/sources.json

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

# 5. Document the service port and start the API gateway by default.
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
