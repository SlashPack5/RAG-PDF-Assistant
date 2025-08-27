# RAG PDF Assistant 💬

This is a small project I made to ask questions about PDF files using AI.  
It uses **RAG (Retrieval-Augmented Generation)**, which means it looks at the PDF content to give answers instead of guessing.

## How it works
1. Upload a PDF
2. The app splits the text into chunks
3. Chunks are converted into embeddings and stored in FAISS
4. You ask a question, and it finds the most relevant chunks
5. The AI generates a concise answer from the PDF

## Features
- Works with any PDF
- Answers are based on the uploaded document
- Uses a Hugging Face model (Falcon or Mistral) and LangChain
- Easy to run in Colab

## Requirements
- Python 3.10+
- `langchain-community`
- `faiss-gpu-cu12`
- `pypdf`
- `transformers`
- `huggingface_hub`

## How to use
1. Open the notebook in Colab
2. Install the required libraries
3. Upload your PDF and run the cells
4. Ask questions and get answers from your document
