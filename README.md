---
title: RAG PDF Assistant
emoji: 💬
colorFrom: yellow
colorTo: purple
sdk: gradio
sdk_version: 5.42.0
app_file: app.py
pinned: true
hf_oauth: false
short_description: Ask questions about any PDF using a Retrieval-Augmented Generation pipeline
---

# RAG PDF Assistant

This is a **web app that lets you ask questions about any PDF document**. It uses **Retrieval-Augmented Generation (RAG)** to:

1. Split PDFs into text chunks
2. Embed them into a vector store using FAISS
3. Retrieve relevant chunks for your query
4. Generate concise answers using a local LLM (Mistral-7B-Instruct)

**Features:**
- Upload any PDF and process it
- Ask questions about its content
- Get answers based on the document (not general knowledge)
- Works fully in the browser with Gradio

**How to use:**
1. Upload a PDF using the “Upload PDF” button
2. Click “Process PDF”
3. Enter your question in the text box
4. Read the answe
