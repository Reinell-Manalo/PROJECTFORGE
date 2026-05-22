#!/bin/sh
# Start Flask backend in background, then start Node.js API server
python artifacts/flask-backend/app.py &
FLASK_PID=$!

# Give Flask a moment to start
sleep 2

# Start Node.js API server (main process)
exec node --enable-source-maps artifacts/api-server/dist/index.mjs
