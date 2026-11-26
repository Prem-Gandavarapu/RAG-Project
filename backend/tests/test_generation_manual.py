
from backend.app.retrieval.retrieval_service import RetrievalService
from backend.app.generation.generation_service import GenerationService


# Initialize services
retrieval = RetrievalService()
generation = GenerationService()

# Ask a question about the uploaded PDF
question = "How does student registration work, and what happens after HOD approval?"

# Retrieve relevant document chunks
context = retrieval.retrieve(
    question=question,
    top_k=5
)

print("\nRetrieved chunks:", len(context))

# Generate an answer using the retrieved context
answer = generation.generate_answer(
    question=question,
    context=context
)

print("\n========== DOCUCHAT ANSWER ==========\n")
print(answer)
