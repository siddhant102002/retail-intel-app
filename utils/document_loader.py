from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_document(file_path):

    path_lower = file_path.lower()

    if path_lower.endswith('.pdf'):
        loader = PyPDFLoader(file_path)

    elif path_lower.endswith('.docx'):
        loader = Docx2txtLoader(file_path)

    else:
        raise ValueError("Unsupported file format. Only PDF and DOCX are supported.")
    
    documents = loader.load()

    return documents

def split_document(documents):
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    
    chunks = text_splitter.split_documents(documents)
    
    return chunks