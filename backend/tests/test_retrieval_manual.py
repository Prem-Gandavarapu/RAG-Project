
from backend.app.retrieval.retrieval_service import RetrievalService

retrieval = RetrievalService()

question = "How does student registration work, and what actions can the HOD perform after a student submits an application?"

results = retrieval.retrieve(
    question=question,
    top_k=5
)

print("\nQuestion:", question)
print("\nRetrieved chunks:", len(results))

for index, result in enumerate(results, start=1):
    print(f"\n--- Result {index} ---")
    print("Page:", result["page_number"])
    print("Distance:", round(result["distance"], 4))
    print("Similarity:", round(result["similarity"], 4))
    print("Text:", result["text"][:500])
