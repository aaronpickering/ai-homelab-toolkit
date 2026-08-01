FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir mcp requests python-dotenv
COPY mcp_server.py .
EXPOSE 9200
CMD ["python", "mcp_server.py"]
