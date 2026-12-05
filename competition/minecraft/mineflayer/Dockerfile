FROM node:22-slim
WORKDIR /sidecar
COPY package.json package-lock.json ./
RUN npm ci --omit=dev
COPY src ./src
EXPOSE 8780
CMD ["node", "src/server.js"]
