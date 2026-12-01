# LLM Drift Selector

Implementação iterativa para seleção de classificadores por LLMs em fluxos com conceitos recorrentes.

## O que já está implementado (MVP + Iteração 1)

- **STAGGER (`river`):** blocos configuráveis (5.000 por padrão em `dev`/`test`) com variação de ordem por semente.
- **Aedes-Culex (`AQT`):** carregador de `data/raw/AedesQuinx.csv` (25 atributos harmônicos `eh_1..eh_25`, 6 faixas de temperatura `T1..T6`, classes `AA`/`CQ`), particionamento **sem interseção de observações** entre reaparições e ajuste automático de bloco tendo `4.000` como referência (`2.000` obs/bloco com 2 ocorrências por faixa).
- **Conjuntos separados de sementes:**
  - Desenvolvimento: `DEV_SEEDS = (101, 102, 103)` (para calibrar limiares e prompts).
  - Teste oficial: `TEST_SEEDS = (1, 2, 3, 4, 5)`.
- **Repositório congelado + identificadores neutros + 3 baselines** (`AlwaysNew`, `BestRecentError`, `StatisticalDistance`).
- **Modos LLM + Sandbox Python (até 4 execuções):** `MockLLMClient` (offline) e `OpenAICompatibleClient` (`GPT-6 Sol` e `Qwen3-32B` local).
- **Experimento 1 multi-semente:** agrega média e desvio padrão por semente e salva `config.json`, `decisions.jsonl`, `per_seed_summary.csv` e `aggregated_summary.csv`.

## Como executar

```bash
# Rodar todos os testes
.venv/bin/pytest -v

# AQT nas 3 sementes de desenvolvimento (baselines + mock LLM)
.venv/bin/llm-drift --dataset aqt --split dev --llm-backend mock --window-size 32

# AQT + STAGGER nas 5 sementes de teste (somente baselines, sem custo de LLM)
.venv/bin/llm-drift --dataset both --split test --llm-backend none --window-size 32

# Rodar com servidor local OpenAI-compatível (ex.: Qwen3-32B via vLLM/Ollama)
.venv/bin/llm-drift --dataset aqt --split test --llm-backend openai --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 --window-size 32
```
