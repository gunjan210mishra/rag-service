from datasets import load_dataset
from app.rag_pipeline import RAGPipeline

dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
df = dataset["train"].to_pandas()

# Check what intents exist related to refunds
print("Unique intents:", df["intent"].unique())

# Take a larger, more diverse sample: 500 rows
sample = df.sample(n=500, random_state=42)  # random_state makes it reproducible

pipeline = RAGPipeline()

questions = sample["instruction"].tolist()
answers = sample["response"].tolist()
metadatas = [{"category": row["category"], "intent": row["intent"]} for _, row in sample.iterrows()]

count = pipeline.ingest_qa_pairs(questions, answers, metadatas, reset=True)
print(f"\nIngested {count} Q&A pairs.\n")

result = pipeline.query_with_generation("how do I get a refund?")
print("\nQuestion:", result["question"])
print("Generated answer:", result["answer"])
print("Retrieval latency (ms):", result["retrieval_latency_ms"])
print("Generation latency (ms):", result["generation_latency_ms"])