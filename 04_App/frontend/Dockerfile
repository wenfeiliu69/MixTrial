# 1. Start from the official Python image.
FROM python:3.12-slim

# 2. Run the next commands in this folder inside the image.
WORKDIR /client

# 3. Install the packages first so Docker can reuse this layer.
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt

# 4. Copy the Streamlit page and its example pair.
COPY app.py pair.json ./

# 5. Document the Streamlit port and start the page.
EXPOSE 8501
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501"]
