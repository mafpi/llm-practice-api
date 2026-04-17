from transformers import pipeline

# ---------------------------
# 1. TEXT GENERATION
# ---------------------------
generator = pipeline("text-generation", model="gpt2")

prompt = "The future of AI in healthcare is"

output = generator(
    prompt,
    max_length=50,
    temperature=0.7,   # controls randomness
    num_return_sequences=1
)

print("=== TEXT GENERATION ===")
print(output[0]["generated_text"])
print()

# ---------------------------
# 2. SENTIMENT ANALYSIS
# ---------------------------
sentiment_analyzer = pipeline("sentiment-analysis")

sentences = [
    "I love this product! It's amazing.",
    "This is the worst experience I've ever had."
]

print("=== SENTIMENT ANALYSIS ===")
for sentence in sentences:
    result = sentiment_analyzer(sentence)[0]
    print(f"Sentence: '{sentence}' -> Label: {result['label']}, Score: {result['score']:.4f}")
print()