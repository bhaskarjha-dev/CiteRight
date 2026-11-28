# Model Cost and Architecture Trade-offs

List prices from `configs/prices.yaml` (effective `2026-11-28`, 1 USD = 85.00 INR) assuming 1800 input tokens (900 cached), 180 output tokens, and 40 query embedding tokens.

| Model | Provider | Free Tier | USD / Answer | INR / Answer | <= 0.50 INR |
|---|---|---|---:|---:|---|
| `qwen3-4b-local` | local_openai | True | $0.000075 | 0.0063 | True |
| `mistral-small-latest` | mistral | True | $0.000242 | 0.0206 | True |
| `gpt-4.1-mini` | openai | False | $0.000746 | 0.0634 | True |
| `gemini-3.5-flash-lite` | google | True | $0.000755 | 0.0642 | True |
| `llama-3.3-70b-versatile` | groq | True | $0.001212 | 0.1030 | True |
| `gemini-4-hydrogen` | google | True | $0.002776 | 0.2359 | True |
| `claude-sonnet-4-5` | anthropic | False | $0.005678 | 0.4826 | True |
