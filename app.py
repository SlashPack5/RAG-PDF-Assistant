!pip install gradio langchain langchain-community langchain-google-genai faiss-cpu pypdf

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
import gradio as gr

# defining the llm
API_KEY = "SECRET"
llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=API_KEY,
        temperature=0.2,
      )

embeddings = GoogleGenerativeAIEmbeddings(
                model="models/text-embedding-004",
                google_api_key=API_KEY,
            )
retrievalQA = None

# defining the prompt
PROMPT_TEMPLATE = """
Use the following context to answer the question at the end.

Rules:
1. If the answer is not in the context, say "I can't find the final answer".
2. Give a detailed, step-by-step, well-structured explanation.
3. Include examples, reasoning, and references to the context.
4. Do NOT summarize too short.

{context}

Question: {question}

Detailed and structured answer:
"""

PROMPT = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])


def process_pdf(file_path):
  global retrievalQA
  # loading the pdf
  loader = PyPDFLoader(file_path.name)
  docs = loader.load()

  # Chunking the docs
  chuncker = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=30)
  chunks = chuncker.split_documents(docs)

  # creating the vector store
  vectore_store = FAISS.from_documents(chunks, embeddings)
  retriever = vectore_store.as_retriever(search_type="similarity", search_kwargs={"k":5})

  retrievalQA = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )

  return "✅ PDF processed successfully! You can now ask questions."




def ask_question(query):
    if retrievalQA is None:
        return "⚠️ Please upload and process a PDF first."
    result = retrievalQA.invoke({"query": query})
    answer = result["result"].split("Helpful Answer:")[-1].strip()
    return answer


# -----------------------------
# Gradio UI
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 📄 RAG PDF Q&A Assistant")

    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            gr.Markdown("### Upload PDF & Process")
            pdf_input = gr.File(
                label="Upload PDF",
                file_types=[".pdf"]
            )

            process_btn = gr.Button("Process PDF", variant="primary")
            status = gr.Textbox(label="Status", interactive=False)

        with gr.Column(scale=2, min_width=500):
            gr.Markdown("### Ask a Question")
            question = gr.Textbox(label="Your Question", placeholder="Type here...")
            answer = gr.Textbox(
                          label="Answer",
                          interactive=False,
                          lines=6,
                          autofocus=False,
                          show_copy_button=True,
                          max_lines=None
                      )

    process_btn.click(process_pdf, inputs=pdf_input, outputs=status)
    question.submit(ask_question, inputs=question, outputs=answer)

demo.queue()
demo.launch(debug=True)