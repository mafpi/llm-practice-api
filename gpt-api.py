from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load pretrained model/tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

# Encode prompt and generate text
prompt = "Explain AI to a 5-year-old:"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(
    **inputs,
    max_length=50,          # Max tokens to generate
    num_return_sequences=1,
    do_sample=True,         # Enable sampling
    temperature=0.7,        # Balance creativity/coherence
    # top_k=50,              # Sample from top 50 tokens
    top_p=0.95             # Nucleus sampling
)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))