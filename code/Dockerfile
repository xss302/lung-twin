FROM python:3.14.0-slim
WORKDIR study
COPY code/requirements.txt code/requirements.txt
RUN python -m pip install --no-cache-dir -r code/requirements.txt
COPY . .
WORKDIR code
ENTRYPOINT ["python", "-B", "-m", "lung_twin.audit"]
