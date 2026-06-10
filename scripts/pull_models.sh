#!/usr/bin/env bash
set -e
echo "Pulling models into Ollama..."
ollama pull nomic-embed-text
ollama pull llama3.1:8b
echo "Done."
