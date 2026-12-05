# The game service image: the contract, the service and every Python backend adapter. Standard library only,
# so it needs nothing beyond Python. A backend's own game stack (Mineflayer's Node sidecar and servers, Netherite's
# build) runs in its own containers, which that backend's compose file adds.
#
#   docker build -f competition/minecraft/deploy/Dockerfile -t halo-mc-game competition/minecraft
FROM python:3.12.8-slim

WORKDIR /app
COPY mcgame ./mcgame
COPY tests ./tests
COPY halo_env/__init__.py halo_env/build_dataset.py ./halo_env/

ENV PYTHONPATH=/app PYTHONUNBUFFERED=1 GAME_BACKEND=fake GAME_PORT=8765

EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=3s --retries=3 \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"GAME_PORT\"]}/v1/health')"

CMD ["sh", "-c", "exec python -m mcgame.server --backend \"$GAME_BACKEND\" --host 0.0.0.0 --port \"$GAME_PORT\" $GAME_OPTIONS"]
