# LLM Drift Selector

Implementação iterativa para seleção de classificadores por LLMs em fluxos com conceitos recorrentes.

## O que já está implementado (MVP + Iterações 1, 2 e 3)

- **STAGGER (`river`):** blocos de `5.000` exemplos em `dev`/`test` com variação de ordem por semente.
- **Aedes-Culex (`AQT`):** carregador de `data/raw/AedesQuinx.csv` (25 atributos `eh_1..eh_25`, 6 faixas de temperatura `T1..T6`, classes `AA`/`CQ`), particionamento sem interseção de observações entre reaparições e blocos de `2.000` observações (`4.000` como referência).
- **Conjuntos separados de sementes:** desenvolvimento `DEV_SEEDS = (101, 102, 103)` e teste oficial `TEST_SEEDS = (1, 2, 3, 4, 5)`.
- **Baselines + calibração em desenvolvimento:** `AlwaysNew`, `BestRecentError` e `StatisticalDistance` (perfis condicionais por classe $P(Y) + P(X|Y)$), com calibração automática em `DEV_SEEDS` salva em `configs/calibrated_thresholds.json`.
- **LLMs prontas para produção (`Qwen3-32B` + `GPT-6 Sol`):**
  - Parser tolerante a blocos `<think>...</think>` (Qwen3) e JSON em blocos markdown.
  - Retentativas com *exponential backoff* em `OpenAICompatibleClient` para erros transitórios (429/5xx/timeout) e registro da versão de modelo reportada pelo servidor.
  - Precisão de floats configurável (`--float-decimals 2|3`) e registro de hashes dos prompts congelados + metadados de inferência local (`--inference-engine`, `--quantization`, `--num-ctx`, `--hardware`) em `config.json`.
  - Checkpointing incremental por decisão (`decisions.jsonl`) e retomada segura com `--resume-dir`.

## Como executar

```bash
# Rodar todos os testes
.venv/bin/pytest -v

# 1. Calibrar limiares das baselines apenas nas sementes de desenvolvimento (32 e 128)
.venv/bin/llm-drift --calibrate --dataset both --window-size both

# 2. Avaliar baselines calibradas nas 5 sementes de teste
.venv/bin/llm-drift --dataset both --split test --window-size both --llm-backend none

# 3. Rodar Qwen3-32B local (ex.: vLLM/Ollama) no AQT w=32 com metadados registrados
.venv/bin/llm-drift --dataset aqt --split test --window-size 32 \
  --llm-backend openai --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 \
  --inference-engine vllm --quantization bf16 --num-ctx 65536 --hardware 1xA100

# 4. Retomar uma execução interrompida sem repetir decisões já salvas
.venv/bin/llm-drift --dataset aqt --split test --window-size 32 \
  --llm-backend openai --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 \
  --resume-dir runs/aqt_test_w32_openai_20261201_194500
```
