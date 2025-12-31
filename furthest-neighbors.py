import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load model and tokenizer
print("Loading model... (this may take a minute)")
model = GPT2LMHeadModel.from_pretrained('gpt2')
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model.eval()

def generate_with_furthest_neighbors(prompt, method='inverse', k=50, max_length=30):
    """Generate text using least likely tokens."""
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    
    for _ in range(max_length):
        with torch.no_grad():
            outputs = model(input_ids)
            logits = outputs.logits[:, -1, :]
            
            if method == 'inverse':
                probs = torch.softmax(logits, dim=-1)
                inverted_probs = 1 - probs
                inverted_probs = inverted_probs / inverted_probs.sum()
                next_token = torch.multinomial(inverted_probs, num_samples=1)
                
            elif method == 'bottom_k':
                probs = torch.softmax(logits, dim=-1)
                bottom_k_values, bottom_k_indices = torch.topk(probs, k, largest=False)
                sample_idx = torch.randint(0, k, (1,))
                next_token = bottom_k_indices[:, sample_idx]
                
            elif method == 'negative_temp':
                temperature = -0.5
                scaled_logits = logits / temperature
                probs = torch.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            
            input_ids = torch.cat([input_ids, next_token], dim=-1)
            
            if next_token.item() == tokenizer.eos_token_id:
                break
    
    return tokenizer.decode(input_ids[0])

# Run examples
print("\n=== INVERSE METHOD ===")
result1 = generate_with_furthest_neighbors(
    "The artificial intelligence model", 
    method='inverse',
    max_length=30
)
print(result1)

print("\n=== BOTTOM-K METHOD ===")
result2 = generate_with_furthest_neighbors(
    "The artificial intelligence model",
    method='bottom_k',
    k=100,
    max_length=30
)
print(result2)

print("\n=== NEGATIVE TEMPERATURE ===")
result3 = generate_with_furthest_neighbors(
    "The artificial intelligence model",
    method='negative_temp',
    max_length=30
)
print(result3)

print("\n=== Done! ===")