# The local eval's game side: Python 3.12, Java 21, Node 22 with the Mineflayer sidecar's modules, and the same Paper
# 1.21.4 build the Modal eval runs. The repo is mounted at run time, so a code change needs no rebuild.
#
#   docker build -f competition/minecraft/deploy/eval.Dockerfile -t halo-mc-eval competition/minecraft
FROM eclipse-temurin:21-jre-jammy AS java
ARG PAPER_URL=https://fill-data.papermc.io/v1/objects/5ee4f542f628a14c644410b08c94ea42e772ef4d29fe92973636b6813d4eaffc/paper-1.21.4-232.jar
ARG PAPER_SHA256=5ee4f542f628a14c644410b08c94ea42e772ef4d29fe92973636b6813d4eaffc
RUN mkdir -p /opt/paper && curl -fsSL --limit-rate 5M -o /opt/paper/paper.jar "$PAPER_URL" \
    && echo "$PAPER_SHA256  /opt/paper/paper.jar" | sha256sum -c -

FROM node:22.12.0-slim AS node

FROM python:3.12.8-slim
ENV JAVA_HOME=/opt/java/openjdk PATH=/opt/java/openjdk/bin:$PATH PYTHONUNBUFFERED=1
COPY --from=java /opt/java/openjdk /opt/java/openjdk
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
COPY --from=java /opt/paper /opt/paper
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm
# The sidecar's modules live outside the mounted repo, which may be read-only; NODE_PATH points node at them.
COPY mineflayer/package.json mineflayer/package-lock.json /opt/sidecar/
RUN cd /opt/sidecar && npm ci --omit=dev
ENV NODE_PATH=/opt/sidecar/node_modules
