from utils.document_loader import load_document, split_document
from utils.rag_pipeline import (
    create_vector_store,
    retrieve_relevant_chunks
)
from utils.claude_api import generate_response


# Load document
documents = load_document("documents/sample_report.pdf")


# Split document into chunks
chunks = split_document(documents)


# Create vector database
vector_store = create_vector_store(chunks)


# User query
query = "What are the key insights from this retail report?"


# Retrieve relevant chunks
retrieved_chunks = retrieve_relevant_chunks(
    vector_store,
    query
)


# Generate Claude response
response = generate_response(
    query,
    retrieved_chunks
)


# Print final AI answer
print("\nAI Response:\n")

print(response)