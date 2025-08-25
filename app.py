import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# --- SETUP ONCE ---
repo_id = "mistralai/Mistral-7B-Instruct-v0.3"

# Load model and tokenizer (public model, no token needed)
tokenizer = AutoTokenizer.from_pretrained(repo_id)
model = AutoModelForCausalLM.from_pretrained(
    repo_id,
    device_map="cpu",   # CPU only
    torch_dtype="auto"
)

# Create text generation pipeline
text_gen_pipeline = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_length=500,
    temperature=0.1,
    device_map="cpu"  # CPU only
)

# Wrap pipeline for LangChain
hf_model = HuggingFacePipeline(pipeline=text_gen_pipeline)

# --- Prompt Template ---
prompt_template = """Use the following pieces of context to answer the question at the end.
If you don't know, say "I can't find the final answer".
{context}
Question: {question}
Helpful Answer:"""

PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

# --- Global variable ---
retrievalQA = None

# --- Functions ---
def process_pdf(file):
    global retrievalQA
    loader = PyPDFLoader(file.name)
    pages = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=30)
    docs = text_splitter.split_documents(pages)
    
    embeddings = HuggingFaceBgeEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device':'cpu'}  # CPU only
    )
    
    vector_store = FAISS.from_documents(docs, embeddings)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":3})
    
    retrievalQA = RetrievalQA.from_chain_type(
        llm=hf_model,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    
    return "PDF processed. You can now ask questions."

def ask_question(query):
    if retrievalQA is None:
        return "Please upload and process a PDF first."
    result = retrievalQA.invoke({"query": query})
    return result['result']

# --- Gradio UI ---
with gr.Blocks() as demo:
    with gr.Row():
        pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
        status = gr.Textbox(label="Status")
    process_btn = gr.Button("Process PDF")

    question = gr.Textbox(label="Ask a question")
    answer = gr.Textbox(label="Answer")

    process_btn.click(process_pdf, inputs=pdf_input, outputs=status)
    question.submit(ask_question, inputs=question, outputs=answer)

demo.launch()
