FROM python:3.13-slim

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY contextlab ./contextlab
COPY deploy ./deploy

ENV CONTEXTLAB_DB=/data/context_platform.db
ENV CONTEXTLAB_PORT=8080
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/v1/health')" || exit 1
CMD ["python3", "-c", "import os; from contextlab.service import PersistentContextStore, ContextPlatformAPI, create_http_server; store=PersistentContextStore(os.environ.get('CONTEXTLAB_DB', '/tmp/ctx.db')); api=ContextPlatformAPI(store, {os.environ.get('CONTEXTLAB_DEV_TOKEN', 'dev-local-token'): ('lakeshore', 'adjuster')}); srv=create_http_server(api, '0.0.0.0', int(os.environ.get('CONTEXTLAB_PORT', '8080'))); srv.serve_forever()"]
