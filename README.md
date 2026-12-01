# LLM Drift Selector

Implementação iterativa para seleção de classificadores por LLMs em fluxos com conceitos recorrentes.

## O que já está implementado (MVP + Iterações 1 e 2)

- **STAGGER (`river`):** blocos de `5.000` exemplos em `dev`/`test` com variação de ordem por semente.
- **Aedes-Culex (`AQT`):** carregador de `data/raw/AedesQuinx.csv` (25 atributos `eh_1..eh_25`, 6 faixas de temperatura `T1..T6`, classes `AA`/`CQ`), particionamento sem interseção de observações entre reaparições e blocos de `2.000` observações (`4.000` como referência).
- **Conjuntos separados de sementes:** desenvolvimento `DEV_SEEDS = (101, 102, 103)` e teste oficial `TEST_SEEDS = (1, 2, 3, 4, 5)`.
- **Baselines + calibração em desenvolvimento:** `AlwaysNew`, `BestRecentError` e `StatisticalDistance` (perfis condicionais por classe $P(Y) + P(X|Y)$, tratando atributos categóricos do STAGGER com distância de variação total e numéricos do AQT com Wasserstein 1D), com calibração automática em `DEV_SEEDS` salva em `configs/calibrated_thresholds.json`.
- **Modos LLM + Sandbox Python (até 4 execuções):** `MockLLMClient` (offline) e `OpenAICompatibleClient` (`GPT-6 Sol` e `Qwen3-32B` local), para janelas de `32` e `128` exemplos.

## Como executar

```bash
# Rodar todos os testes
.venv/bin/pytest -v

# 1. Calibrar limiares das baselines apenas nas sementes de desenvolvimento (32 e 128)
.venv/bin/llm-drift --calibrate --dataset both --window-size both

# 2. Avaliar baselines calibradas nas 5 sementes de teste (STAGGER e AQT, janelas 32 e 128)
.venv/bin/llm-drift --dataset both --split test --window-size both --llm-backend none

# 3. Rodar com servidor local OpenAI-compatível (ex.: Qwen3-32B via vLLM/Ollama)
.venv/bin/llm-drift --dataset aqt --split test --window-size both --llm-backend openai --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1
```
