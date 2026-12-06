# LLM Drift Selector

Implementação iterativa para seleção de classificadores por LLMs em fluxos com conceitos recorrentes.

## O que já está implementado (Experimento 1 completo)

- **STAGGER (`river`):** blocos de `5.000` exemplos em `dev`/`test` com variação de ordem por semente.
- **Aedes-Culex (`AQT`):** carregador de `data/raw/AedesQuinx.csv` (25 atributos `eh_1..eh_25`, 6 faixas de temperatura `T1..T6`, classes `AA`/`CQ`), particionamento sem interseção de observações entre reaparições e blocos de `2.000` observações (`4.000` como referência).
- **Conjuntos separados de sementes:** desenvolvimento `DEV_SEEDS = (101, 102, 103)` e teste oficial `TEST_SEEDS = (1, 2, 3, 4, 5)`.
- **Baselines + calibração em desenvolvimento:** `AlwaysNew`, `BestRecentError` e `StatisticalDistance` (perfis condicionais por classe $P(Y) + P(X|Y)$), com calibração automática em `DEV_SEEDS` salva em `configs/calibrated_thresholds.json`.
- **LLMs prontas para produção (`Qwen3-32B` + `GPT-6 Sol`):**
  - Parser tolerante a `<think>...</think>`, JSON em markdown e blocos ` ```python ` diretos.
  - Retentativas com *exponential backoff* (e espera longa para 429 TPM/RPM), precisão configurável (`--float-decimals 2|3`), checkpointing incremental (`decisions.jsonl` + `--resume-dir`) e progresso ao vivo.
- **Métricas e análise pareada do Experimento 1:**
  - Média, desvio padrão e IQR por seletor, tokens/decisão, execuções e falhas de Python, e erro médio nos 200 passos separado por desfecho (`same_context`, `wrong_context`, `new_classifier`).
  - Diferenças pareadas por semente (`paired_differences.csv`/`.json`) comparando `Python - Direct`, `Modelo A - Modelo B` e `LLM - Baselines`, com `--analyze-dirs` para cruzar execuções separadas.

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

# 4. Cruzar resultados e gerar diferenças pareadas de diretórios separados (ex.: Qwen3 + GPT-6 Sol)
.venv/bin/llm-drift --analyze-dirs runs/run_qwen3 runs/run_gpt6
```
