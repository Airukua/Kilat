# Inference, Export & Serving

## Local Text Generation (`TextGenerator` & `GenerationConfig`)

Load a trained checkpoint with `KilatTransformer.from_pretrained` and its tokenizer with `kilat.data.tokenizer.AutoTokenizer.from_pretrained`, then wrap both in `TextGenerator`:

```python
from kilat import GenerationConfig, KilatTransformer, TextGenerator
from kilat.data.tokenizer import AutoTokenizer

ckpt_dir = "./checkpoints/my_moe_model/checkpoint-best"
model = KilatTransformer.from_pretrained(ckpt_dir)
tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)

gen_cfg = GenerationConfig(
    max_new_tokens=128,
    do_sample=True,
    temperature=0.75,
    top_k=50,
    top_p=0.92,
    repetition_penalty=1.15,
)
generator = TextGenerator(model, tokenizer, default_config=gen_cfg)
output = generator.generate("The future of sub-quadratic attention is")
print(output)
```

### `GenerationConfig` Defaults

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `max_length` | `int` | `100` | Maximum total sequence length (prompt + generated tokens). |
| `max_new_tokens` | `Optional[int]` | `None` | Maximum new tokens to generate; takes precedence over `max_length` when set. |
| `min_length` | `int` | `0` | Minimum total sequence length before EOS is allowed (`0` disables). |
| `do_sample` | `bool` | `False` | `False` = deterministic greedy decoding; `True` = stochastic sampling. |
| `temperature` | `float` | `1.0` | Sampling temperature (used when `do_sample=True`). |
| `top_k` | `int` | `50` | Top-k filtering (`0` disables). |
| `top_p` | `float` | `1.0` | Nucleus sampling threshold (`1.0` disables). |
| `repetition_penalty` | `float` | `1.0` | Penalty for repeated tokens (`1.0` disables). |
| `num_beams` | `int` | `1` | Beam search width (`1` disables beam search). |

All parameters above can also be overridden per call in `generator.generate(prompt, ...)`.

## Exporting to Hugging Face Format (`kilat export-hf`)

Export a Kilat checkpoint into a standalone Hugging Face directory (`model.safetensors`, `config.json`, tokenizer files, and `AutoModelForCausalLM` modeling code):

```bash
kilat export-hf \
  --checkpoint ./checkpoints/my_moe_model/checkpoint-best \
  --output ./checkpoints/my_moe_model_hf
```

By default, `kilat export-hf` writes `model.safetensors` and runs forward validation on the exported directory (use `--skip-validation` to skip or `--no-safetensors` to write `pytorch_model.bin`).

## OpenAI-Compatible FastAPI Serving (`kilat[serving]`)

Install the serving extra (`pip install "kilat[serving]"`), then create and run the FastAPI app from `kilat.integrations.serving.create_app`:

```python
import uvicorn
from kilat import KilatTransformer
from kilat.data.tokenizer import AutoTokenizer
from kilat.integrations.serving import create_app

ckpt_dir = "./checkpoints/my_moe_model/checkpoint-best"
model = KilatTransformer.from_pretrained(ckpt_dir)
tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, local_files_only=True)

app = create_app(model, tokenizer, model_id="kilat-150m")
uvicorn.run(app, host="127.0.0.1", port=8000)
```

### Exposed Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Returns `{"status": "healthy", "model": "<model_id>"}`. |
| `GET /v1/models` | Returns OpenAI-compatible model list (`ModelListResponse`). |
| `POST /v1/chat/completions` | Chat completions endpoint supporting both non-streaming JSON and SSE token streaming (`"stream": true`). |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "kilat-150m",
    "messages": [{"role": "user", "content": "Explain exponential decay attention."}],
    "max_tokens": 128,
    "temperature": 0.7
  }'
```

> [!IMPORTANT]
> **CORS Security Default (`SEC-CORS-1`)**: Cross-origin requests are **disabled by default** (`allow_origins=[]`). To permit browser clients from specific origins, set `KILAT_CORS_ORIGINS` as a comma-separated list:
> ```bash
> export KILAT_CORS_ORIGINS="https://app.example.com,http://localhost:3000"
> ```
