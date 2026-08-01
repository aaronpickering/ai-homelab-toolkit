FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir mcp requests python-dotenv
COPY z840_mcp.py .
EXPOSE 9200
CMD ["python", "z840_mcp.py"]
