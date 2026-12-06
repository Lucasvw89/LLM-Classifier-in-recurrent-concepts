# LLM Drift Selector

Implementação completa da proposta **Seleção de classificadores por LLMs em fluxos com conceitos recorrentes**, cobrindo **Experimento 1** (oráculo de mudanças em STAGGER e AQT), **Experimento 2** (fluxo contínuo sem oráculo com detector estatístico + comparação com SELeCT) e exportação de relatórios/tabelas.

---

## Instalação

```bash
cd /Users/danny/.gemini/antigravity/scratch/llm-drift-selector
uv venv --python 3.11
uv pip install -e ".[dev]"

# Verificar que todos os testes passam
.venv/bin/pytest -v
```

---

## Visão geral dos módulos

- **Fluxos de dados (`src/llm_drift_selector/streams/`):**
  - `stagger.py`: gerador `river.datasets.synth.STAGGER` (blocos de `5.000` exemplos em `dev`/`test`, variação de ordem por semente).
  - `aqt.py`: carregador de `data/raw/AedesQuinx.csv` (`25` atributos `eh_1..eh_25`, `6` faixas de temperatura `T1..T6`, classes `AA`/`CQ`), garantindo **observações disjuntas** entre reaparições e ajuste automático tendo `4.000` como referência (`2.000` obs/bloco com 2 ocorrências por faixa).
  - `seeds.py`: sementes disjuntas de desenvolvimento `DEV_SEEDS = (101, 102, 103)` e teste `TEST_SEEDS = (1, 2, 3, 4, 5)`.
- **Seletores, baselines e sandbox Python (`src/llm_drift_selector/selectors/`, `sandbox/`):**
  - `AlwaysNewSelector`, `BestRecentErrorSelector`, `StatisticalDistanceSelector` (perfis condicionais por classe $P(Y) + P(X \mid Y)$).
  - `LLMSelector` (modos `direct` e `python_optional` com até `4` execuções em subprocesso isolado, parser tolerante a `<think>...</think>`, JSON em markdown e blocos ` ```python `).
  - `OpenAICompatibleClient` (funciona com OpenAI, Google AI Studio, Groq, vLLM, Ollama, SGLang; retentativas com backoff para `429`/5xx e captura da versão de modelo reportada).
- **Avaliação, calibração e relatórios (`src/llm_drift_selector/eval/`):**
  - `experiment1.py` & `multi_seed.py`: Experimento 1 com oráculo de mudanças, checkpointing incremental (`decisions.jsonl`) e métricas de recuperação, falso reuso, `Err@200` (total e por desfecho) e dispersão (`std`, `IQR`).
  - `experiment2.py` & `detectors.py`: Experimento 2 sem oráculo com detector de taxa de erro (`ADWINErrorDetector` ou `TwoWindowZTestDetector`), coleta rotulada de `32`/`128` exemplos enquanto o classificador ativo continua prevendo, amostra histórica sem contaminação da cauda pré-alarme, e métricas de acurácia prequential, erros nos `200` passos pós-mudança real e atraso de detecção.
  - `select_runner.py`: ponte para o repositório oficial `BenHals/SELeCT` (`--select-python` + `--select-repo`) e linha de base bayesiana nativa em Python 3.11 (`select_bayesian_native`).
  - `paired.py` & `report.py`: diferenças pareadas por semente (`Python - Direct`, `Modelo A - Modelo B`, `LLM - Baselines`, `LLM - SELeCT`) e exportação automática de `report.md` + `tables.tex` com amostras qualitativas de código Python gerado.

---

## Como usar

### 1. Calibração (apenas nas sementes de desenvolvimento `DEV_SEEDS`)

```bash
# Calibrar limiares de novidade das baselines do Experimento 1 (STAGGER e AQT, janelas 32 e 128)
.venv/bin/llm-drift --calibrate --dataset both --window-size both

# Calibrar delta do ADWIN para o Experimento 2 no AQT
.venv/bin/llm-drift --experiment 2 --calibrate --dataset aqt --window-size 32
```

Os valores calibrados ficam salvos em `configs/calibrated_thresholds.json` e `configs/calibrated_exp2.json` e são carregados automaticamente nas execuções seguintes.

---

### 2. Experimento 1 (mudanças informadas por oráculo)

```bash
# Avaliar apenas baselines nas 5 sementes de teste (STAGGER e AQT, janelas 32 e 128)
.venv/bin/llm-drift --dataset both --split test --window-size both --llm-backend none

# Teste rápido em 1 semente com API OpenAI-compatível (ex.: Gemini / Groq / local)
export GEMINI_API_KEY="sua-chave"
.venv/bin/llm-drift --dataset aqt --split single --seed 101 --window-size 32 \
  --float-decimals 2 --llm-backend openai --model gemini-3.5-flash-lite \
  --base-url https://generativelanguage.googleapis.com/v1beta/openai/ \
  --api-key-env GEMINI_API_KEY

# Rodada oficial com Qwen3-32B local (vLLM/Ollama) registrando metadados de inferência
.venv/bin/llm-drift --dataset aqt --split test --window-size 32 \
  --llm-backend openai --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 \
  --inference-engine vllm --quantization bf16 --num-ctx 65536 --hardware 1xA100

# Retomar uma execução interrompida sem repetir decisões já gravadas
.venv/bin/llm-drift --dataset aqt --split test --window-size 32 \
  --llm-backend openai --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 \
  --resume-dir runs/aqt_test_w32_openai_20261206_180000
```

---

### 3. Experimento 2 (fluxo contínuo sem oráculo no AQT vs. SELeCT)

```bash
# Fluxo completo com ADWIN + baselines + select_bayesian_native (offline / sem custo de LLM)
.venv/bin/llm-drift --experiment 2 --dataset aqt --split test --window-size 32 --llm-backend none

# Fluxo completo com LLM + detector estatístico (ex.: z-test ou adwin)
.venv/bin/llm-drift --experiment 2 --dataset aqt --split test --window-size 32 \
  --detector adwin --llm-backend openai --model Qwen/Qwen3-32B \
  --base-url http://localhost:8000/v1

# Incluir a implementação oficial de BenHals/SELeCT (em um ambiente Python 3.7/3.8 separado)
.venv/bin/llm-drift --experiment 2 --dataset aqt --split test --window-size 32 \
  --llm-backend openai --model Qwen/Qwen3-32B --base-url http://localhost:8000/v1 \
  --select-python /caminho/para/env-select/bin/python \
  --select-repo /caminho/para/SELeCT
```

---

### 4. Análise pareada entre execuções e exportação de relatório

Cada execução já gera automaticamente `report.md`, `tables.tex`, CSVs e JSONs no diretório `runs/<run_id>/`. Para cruzar modelos executados separadamente (ex.: `Qwen3-32B` em GPU + `GPT-6 Sol` via API) ou regenerar tabelas:

```bash
# Cruzar diretórios do Experimento 1 e calcular diferenças pareadas (GPT-6 Sol vs Qwen3-32B, Python vs Direct, LLM vs Baselines)
.venv/bin/llm-drift --analyze-dirs runs/run_qwen3 runs/run_gpt6

# Exportar ou atualizar report.md e tables.tex de qualquer diretório existente
.venv/bin/llm-drift --export-report runs/aqt_single_w32_openai_20261206_175623
```

---

### Flags úteis de CLI
- `--rpm <N>` / `--tpm <N>` / `--min-request-interval <S>`: limita a taxa de requisições/minuto, tokens/minuto ou intervalo mínimo (s) no cliente antes de disparar chamadas, evitando `429` em chaves gratuitas.
- `--float-decimals {2,3}`: reduz tokens em prompts tabulares do AQT (`2` economiza ~15–20% em `w=128`).
- `--quiet`: suprime o log de progresso ao vivo por decisão.
- `--max-python-execs` / `--python-timeout`: controla orçamento e tempo do sandbox Python.
- `--inference-engine`, `--quantization`, `--num-ctx`, `--hardware`: registra configuração de inferência local em `config.json`.
