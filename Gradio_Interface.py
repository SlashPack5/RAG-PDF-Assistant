!pip install gradio langchain-community pypdf faiss-gpu-cu12 transformers huggingface_hub
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from huggingface_hub import login

# -----------------------------
# Hugging Face Login & Model Setup
# -----------------------------
login(token="SECRET")

repo_id = "mistralai/Mistral-7B-Instruct-v0.3"
tokenizer = AutoTokenizer.from_pretrained(repo_id, use_auth_token=True)
model = AutoModelForCausalLM.from_pretrained(
    repo_id,
    device_map="auto",
    torch_dtype="auto",
    use_auth_token=True
)
text_gen_pipeline = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=200,
    temperature=0.1,
    device_map="auto"
)
hf_model = HuggingFacePipeline(pipeline=text_gen_pipeline)

PROMPT_TEMPLATE = """Use the following pieces of context to answer the question at the end. Please follow the rules:
1. If you don't know the answer, say "I can't find the final answer".
2. Keep your answer concise (max 5 sentences).

{context}

Question: {question}

Helpful Answer:
"""
PROMPT = PromptTemplate(template=PROMPT_TEMPLATE, input_variables=["context", "question"])

retrievalQA = None

# -----------------------------
# Functions
# -----------------------------
def process_pdf(file):
    global retrievalQA
    loader = PyPDFLoader(file.name)
    pages = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=30)
    docs = text_splitter.split_documents(pages)

    embeddings = HuggingFaceBgeEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device':'cuda'}
    )
    vector_store = FAISS.from_documents(docs, embeddings)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":2})

    retrievalQA = RetrievalQA.from_chain_type(
        llm=hf_model,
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
            pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
            process_btn = gr.Button("Process PDF", variant="primary")
            status = gr.Textbox(label="Status", interactive=False)
        with gr.Column(scale=2, min_width=500):
            gr.Markdown("### Ask a Question")
            question = gr.Textbox(label="Your Question", placeholder="Type here...")
            answer = gr.Textbox(label="Answer", interactive=False)

    # Actions
    process_btn.click(process_pdf, inputs=pdf_input, outputs=status)
    question.submit(ask_question, inputs=question, outputs=answer)

demo.launch()
