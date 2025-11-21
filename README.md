# 📄 RAG PDF Q&A Assistant (Gemini 2.x Flash)

A simple and fast RAG chatbot that lets you upload a PDF, process it, and ask any question about its content.  
It uses **Gemini 2.x Flash**, **LangChain**, **FAISS**, and **Gradio**.


## 🚀 Features
- Upload any PDF  
- Extract and chunk text  
- Create embeddings with Google’s `text-embedding-004`  
- Store and search chunks using FAISS  
- Ask questions and get detailed answers using **Gemini 2.x Flash**  
- Simple, clean Gradio interface


## 📂 Project Structure
app.py
app.ipynb
requirements.txt
README.md


## 🛠️ Installation

### 1. Install dependenciesbash
pip install -r requirements.txt

### 2. Add your Gemini API key
**Linux/Mac**
export GEMINI_API_KEY="YOUR_KEY"

**Windows PowerShell**
setx GEMINI_API_KEY "YOUR_KEY"


## ▶️ Run the App
python app.py
Then open:
http://127.0.0.1:7860


## 📝 How It Works
1. Load PDF using `PyPDFLoader`
2. Split text into small chunks  
3. Embed chunks with `text-embedding-004`
4. Store them in FAISS  
5. When you ask a question:
   - The system finds similar chunks  
   - Sends them + your question to **Gemini 2.x Flash**  
   - The model answers based only on the PDF


## 🧠 Prompt Used
PROMPT_TEMPLATE = """
Use the following context to answer the question.

Rules:
1. If the answer is not in the context, say "I can't find the final answer".
2. Give a detailed, step-by-step explanation.

{context}

Question: {question}

Detailed Answer:
"""


## 🧩 Technologies
- Gemini **2.x Flash**
- LangChain
- FAISS
- Gradio
- PyPDFLoader


## ⚠️ Notes
- Scanned PDFs (images) won’t extract text → requires OCR  
- Works with any of:
  - `gemini-2.0-flash`
  - `gemini-2.5-flash`


## ⭐ Enjoy
Feel free to enhance, customize, or use it in your own projects!
