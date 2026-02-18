# Automação de Experimentos Com TSFMs Para Series Temporais

**Título do TCC:** Automação de Experimentos Envolvendo Aplicação de Modelos Fundamentais de LLMs para Previsão de Séries Temporais em Cenários de Dados Escassos

**Alunos:** Matheus de Souza Figueiredo

**Semestre de Defesa:** 2025-2

[PDF do TCC](tcc.pdf)


# TL;DR

Sistema completo para comparação de modelos foundation (Chronos, Lag-Llama) e estatísticos (ARIMA, LSTM) em previsão de séries temporais, com integração R + Python e experimentos automatizados.

## Requisitos

### Obrigatórios
- **Python 3.8+** (recomendado: 3.12)
- **R 4.0+** (recomendado: 4.5)
- **Git**: Para clonar repositórios dos modelos
- **~5-10 GB** de espaço em disco
- **8 GB RAM** (mínimo), 16 GB recomendado

### Opcionais
- **GPU NVIDIA** com CUDA: Para acelerar Chronos/Lag-Llama
- **Docker**: Para ambiente isolado e reprodutível

## Para rodar

### Instalação Local

```bash
# 1. Setup inicial (uma vez, 30-60 minutos)
python3 scripts/bootstrap.py

# 2. Executar todos os experimentos (30-90 minutos)
./scripts/run_all_experiments.sh

# 3. Resultados prontos em results/
ls -R results/
```

### Com Docker

```bash
# 1. Construir a imagem
docker-compose build

# 2. Executar todos os experimentos
docker-compose run --rm experiments
```


# Descrição Geral

Este projeto implementa e compara **três abordagens** para previsão de séries temporais:

## Modelos Foundation (LLMs)
- **Chronos** (Amazon): Modelo transformer baseado em T5 adaptado para forecasting zero-shot
- **Lag-Llama**: Modelo foundation baseado em arquitetura Llama para séries temporais probabilísticas

## Modelo Estatístico (Baseline)
- **ARIMA**: Modelo estatístico clássico (AutoRegressive Integrated Moving Average)

O sistema integra Python (para executar os modelos LLM) com R (para orquestrar experimentos usando frameworks daltoolbox e tspredit), permitindo:

- ✅ **Previsão zero-shot**: Sem necessidade de treino adicional
- ✅ **Fine-tuning**: Adaptação para datasets específicos
- ✅ **Rolling origin**: Validação temporal realista
- ✅ **Steps ahead**: Previsão multi-passo
- ✅ **Métricas completas**: SMAPE, R², MSE, MAE

## Datasets

O sistema está configurado para 5 datasets de séries temporais reais:

| Dataset       | Séries | Observações | Fonte                |
|---------------|--------|-------------|----------------------|
| **climate**   | 9      | 63          | Dados climáticos     |
| **emissions** | 19     | 61          | Emissões CO₂         |
| **fertilizers**| 29    | 62          | Uso de fertilizantes |
| **gdp**       | 9      | 54          | PIB por país         |
| **pesticides**| 9      | 33          | Uso de pesticidas    |
| **Total**     | **75** | -           | -                    |

## Escopo dos Experimentos

- **75 séries** × 3 modelos = **225 experimentos**
- Cada série: 5-11 testes rolling origin + 1 teste steps ahead
- Total: **~450 registros** de predições por modelo
- Formato: **.rdata** (nativo R) + **CSV** + **JSON**

---

## 📋 Índice

1. [Início Rápido](#início-rápido)
2. [Instalação e Configuração](#instalação-e-configuração)
3. [Arquitetura](#arquitetura)
4. [Execução de Experimentos](#execução-de-experimentos)
5. [Estrutura de Resultados](#estrutura-de-resultados)
6. [Análise de Resultados](#análise-de-resultados)
7. [Integração R-Python](#integração-r-python)
8. [Fluxo Completo de Dados](#fluxo-completo-de-dados)
9. [Troubleshooting](#troubleshooting)
10. [Referência de Comandos](#referência-de-comandos)
11. [Detalhes Técnicos Avançados](#detalhes-técnicos-avançados)

---

# Funcionalidades

O sistema implementa uma pipeline completa de experimentos de séries temporais com as seguintes funcionalidades principais:

* **Integração R + Python via reticulate**
   * Python executa os modelos LLM (Chronos, Lag-Llama)
   * R orquestra os experimentos usando frameworks daltoolbox e tspredit
   * Comunicação bidirecional entre as linguagens
   * Configuração automática do ambiente Python correto

* **Três Modelos de Previsão**
   * **Chronos** (Amazon): Modelo transformer baseado em T5 para forecasting zero-shot
   * **Lag-Llama**: Modelo foundation baseado em Llama para séries temporais probabilísticas
   * **ARIMA**: Modelo estatístico clássico como baseline

* **Experimentos Automatizados**
   * Rolling origin: Validação temporal realista movendo a janela de teste
   * Steps ahead: Previsão multi-passo (prediz múltiplos passos de uma vez)
   * Ajuste automático de train/test size para séries curtas
   * Scripts Python orquestram todo o pipeline

* **Suporte a Múltiplos Modos**
   * Zero-shot: Usa modelos pré-treinados sem treino adicional
   * Fine-tuning: Adapta modelos para datasets específicos
   * CPU e GPU (CUDA, Apple Silicon MPS)

* **Resultados Estruturados**
   * Formato nativo R (.rdata) com todas as métricas
   * Conversão automática para CSV e JSON
   * Métricas completas: SMAPE, R², MSE, MAE
   * Organização por modelo e dataset

* **Reprodutibilidade e Isolamento**
   * Bootstrap automatizado com verificação de pré-requisitos
   * Ambiente virtual Python isolado
   * Suporte Docker para 100% reprodutibilidade
   * Download automático de modelos pré-treinados

---

## Início Rápido

### Para Usuários Iniciantes

Se você quer apenas executar os experimentos rapidamente:

```bash
# 1. Clone o repositório
git clone <repository-url>
cd llm-prediction

# 2. Configure o ambiente (5-15 minutos)
python3 scripts/bootstrap.py

# 3. Execute um experimento de teste
python3 scripts/run_chronos.py --datasets climate --device cpu

# 4. Veja os resultados
cat results/chronos/climate/climate_results.csv
```

### Para Usuários Docker

A forma mais simples e reprodutível:

```bash
# 1. Construir a imagem (contém tudo pré-configurado)
docker-compose build

# 2. Executar todos os experimentos
docker-compose run --rm experiments

# 3. Resultados estarão em /results
ls -R results/
```

### Fluxo Completo (3 Comandos)

```bash
# 1. Setup inicial (uma vez)
python3 scripts/bootstrap.py

# 2. Executar todos os experimentos (30-90 min)
./scripts/run_all_experiments.sh

# 3. Resultados prontos para análise
python3 -c "import pandas as pd; print(pd.read_csv('results/chronos/climate/climate_results.csv').head())"
```

---

## Instalação e Configuração

### Pré-requisitos

#### Obrigatórios
- **Python 3.8+** (recomendado: 3.12)
- **R 4.0+** (recomendado: 4.5)
- **Git**: Para clonar repositórios dos modelos
- **~5-10 GB** de espaço em disco

#### Opcionais
- **GPU NVIDIA** com CUDA: Para acelerar Chronos/Lag-Llama
- **Docker**: Para ambiente isolado e reprodutível
- **16 GB RAM**: Recomendado (mínimo 8 GB)

### Instalação Local

#### O que o Bootstrap Faz?

O script `scripts/bootstrap.py` automatiza **todo o processo de configuração**:

1. **Verificação de Pré-requisitos** ⚙️
   - Valida Python 3.8+, pip, git
   - Verifica compatibilidade do sistema

2. **Criação do Ambiente Virtual** 🐍
   - Cria `.venv/` com Python isolado
   - Detecta e corrige incompatibilidades de versão

3. **Instalação do Chronos** 📦
   - Clona: `https://github.com/amazon-science/chronos-forecasting.git`
   - Localização: `chronos/aws_chronos/`
   - Instala: `torch`, `transformers`, `chronos-forecasting`, `gluonts`
   - Tempo: ~5-10 minutos

4. **Instalação do Lag-Llama** 🦙
   - Clona: `https://github.com/time-series-foundation-models/lag-llama.git`
   - Localização: `llama/lag_llama/`
   - Instala: `gluonts[torch]<=0.14.4`, `pytorch-lightning`, `pandas>=2.2.0`
   - Tempo: ~10-15 minutos

5. **Download dos Modelos Pré-treinados** 🔽
   - Lag-Llama: `~700 MB` do Hugging Face → `llama/models/lag-llama.ckpt`
   - Chronos: Baixado automaticamente na primeira execução (cache: `~/.cache/huggingface/`)
   - Tempo: ~5-10 minutos (depende da conexão)

6. **Instalação de Pacotes R** 📊
   - Do GitHub: `daltoolbox`, `tspredit`
   - Do CRAN: `reticulate`, `dplyr`, `ggplot2`, `stringr`
   - **Tempo: 15-30 minutos** (compilação de código C/C++)
   - ⚠️ **Nota**: Esta etapa é demorada devido à compilação nativa

7. **Criação de Diretórios** 📁
   - `llama/outputs/`, `chronos/outputs/`, `results/`

#### Executar o Bootstrap

```bash
# Navegue até o diretório do projeto
cd llm-prediction

# Instalação padrão (recomendada)
python3 scripts/bootstrap.py
```

**Saída esperada:**

```
🔍 Verificando Pré-requisitos...
✅ Python 3.12 detectado
✅ pip encontrado
✅ R encontrado
✅ git encontrado

📦 Criando Ambiente Virtual...
Criando novo venv com Python 3.12.10...

📥 Instalando Chronos...
Clonando Chronos do GitHub...
Instalando dependências do Chronos...
✅ Chronos instalado com sucesso!

📥 Instalando Lag-Llama...
Clonando lag-llama do GitHub...
Instalando pandas (versão compatível com Python 3.13)...
Instalando dependências do lag-llama...
✅ Lag-Llama instalado com sucesso!

🔽 Baixando Modelos...
Baixando modelo Lag-Llama do HuggingFace...
✅ Modelo Lag-Llama baixado com sucesso!

📦 Instalando Pacotes R...
Nota: A instalação de pacotes R pode levar 10-30 minutos...
Instalando daltoolbox do GitHub... (10-20 mins)
Instalando tspredit do GitHub... (5-10 mins)
✅ Pacotes R instalados com sucesso!

📁 Criando Diretórios de Saída...
✅ Todos os diretórios criados!

✅ Bootstrap Completo!
```

**Tempo total:** 30-60 minutos (primeira instalação)

#### Verificar a Instalação

```bash
# Verificar estrutura criada
ls -la .venv/
ls -la chronos/aws_chronos/
ls -la llama/lag_llama/
ls -la llama/models/lag-llama.ckpt

# Testar Python
.venv/bin/python -c "import torch; import gluonts; print('OK')"

# Testar R
Rscript -e "library(daltoolbox); library(tspredit); library(reticulate); cat('OK\n')"
```

### Instalação Docker

#### Opção Mais Simples

```bash
# 1. Construir a imagem (contém TUDO)
docker-compose build

# Pronto! Ambiente completo configurado
```

#### Vantagens do Docker

- ✅ **Sem dependências no host**: Apenas Docker necessário
- ✅ **100% reprodutível**: Mesmos resultados em qualquer máquina
- ✅ **Ambiente completo**: R 4.3.0 + Python 3.x + todos os pacotes
- ✅ **Isolamento total**: Não interfere com seu sistema
- ✅ **Modelos pré-instalados**: Chronos e Lag-Llama incluídos

#### O que a Imagem Contém

- Base: Ubuntu com R 4.3.0
- Python 3.x com venv configurado
- Pacotes R: `daltoolbox`, `tspredit`, `reticulate`
- Chronos e Lag-Llama instalados
- Modelos pré-baixados (se disponíveis)

#### Usar o Container

```bash
# Executar experimentos
docker-compose run --rm experiments

# Shell interativo
docker-compose run --rm experiments bash

# Comando específico
docker-compose run --rm experiments python3 scripts/run_chronos.py --help
```

### Troubleshooting da Instalação

#### Erro: "Python version too old"

```bash
# Verificar versão
python3 --version

# Instalar Python 3.12
# macOS:
brew install python@3.12

# Linux (Ubuntu/Debian):
sudo apt update
sudo apt install python3.12 python3.12-venv

# Executar com versão específica
python3.12 scripts/bootstrap.py
```

#### Erro: "git not found"

```bash
# macOS:
brew install git

# Linux:
sudo apt install git

# Windows:
# Baixe de: https://git-scm.com/download/win
```

#### Erro: "R not found" ou "Rscript not found"

```bash
# macOS:
brew install r

# Linux:
sudo apt install r-base r-base-dev

# Verificar instalação
Rscript --version
```

#### Erro: "Failed to download Lag-Llama model"

```bash
# Verificar conexão com internet
ping huggingface.co

# Download manual (alternativa)
# 1. Acesse: https://huggingface.co/time-series-foundation-models/Lag-Llama
# 2. Baixe: lag-llama.ckpt
# 3. Coloque em: llama/models/lag-llama.ckpt
```

#### Instalação de Pacotes R Travou

```bash
# 1. Cancelar com Ctrl+C

# 2. Limpar cache do R
rm -rf ~/.R/

# 3. Instalar manualmente
R
> install.packages("remotes")
> remotes::install_github("cefet-rj-dal/daltoolbox")
> remotes::install_github("cefet-rj-dal/tspredit")
```

#### Erro: "Reticulate Segmentation Fault"

- **Causa**: Incompatibilidade entre Python do venv e system Python
- **Solução**: Certificar-se de que `RETICULATE_PYTHON` está configurado antes de carregar `library(reticulate)`
- Veja seção [Integração R-Python](#integração-r-python) para detalhes

---

# Arquitetura

O sistema usa uma **arquitetura híbrida** que combina:
- **Python**: Implementa os modelos LLM (Chronos, Lag-Llama)
- **R**: Orquestra os experimentos (daltoolbox, tspredit)
- **reticulate**: Ponte entre os dois mundos

## Fluxo de Execução

```mermaid
flowchart TD
    A[Script de Bootstrap<br/>scripts/bootstrap.py<br/>- Instala dependências Python<br/>- Clona repositórios dos modelos<br/>- Instala pacotes R<br/>- Baixa modelos pré-treinados]
    B[Ambiente Configurado<br/>- Python 3.12 venv<br/>- R 4.5+ com pacotes<br/>- Modelos pré-treinados]
    C[Scripts de Experimentos<br/>run_chronos.py | run_llama.py | run_arima.py]
    D[Integração R-Python<br/>ts_chronos.R ↔ ts_chronos.py<br/>ts_lag_llama.R ↔ ts_lag_llama.py<br/>ts_arima nativo R]
    E[Framework de Experimentos<br/>experiment.R daltoolbox + tspredit<br/>- run_ml: executa experimentos<br/>- train: treina modelos<br/>- test: valida e prediz]
    F[Resultados Brutos<br/>datasets/{dataset}/results/{series}/*.rdata<br/>- Dados binários R<br/>- Predições + métricas]
    G[Cópia para Diretório Centralizado<br/>results/{model}/{dataset}/*.rdata]
    H[Script de Conversão<br/>convert_results.py<br/>- Lê arquivos .rdata<br/>- Converte para CSV e JSON]
    I[Resultados Finais<br/>results/{model}/{dataset}/{dataset}_results.csv,json<br/>- Formato tabulado pronto para análise]
    
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
```

## Fluxo de Chamadas R-Python

```mermaid
flowchart TD
    A[1. Script Python<br/>run_chronos.py]
    B[2. Rscript -e 'R_CODE']
    C[3. Carrega bibliotecas R<br/>library daltoolbox<br/>library tspredit<br/>library reticulate]
    D[4. Configura ambiente Python<br/>Sys.setenv RETICULATE_PYTHON]
    E[5. Source integração R<br/>source ts_chronos.R]
    F[6. Carrega módulo Python<br/>reticulate::source_python ts_chronos.py]
    G[7. Source experiment.R do dataset<br/>source datasets/climate/experiment.R]
    H[8. Para cada série<br/>model ← ts_chronos<br/>run_ml x, filename, model, train_size, test_size]
    I[9. run_ml chama<br/>wf_experiment → train → test]
    J[10. test chama predict<br/>predict model, x, steps_ahead=1]
    K[11. predict.ts_chronos método S3<br/>- Converte dados para DataFrame<br/>- Chama .GlobalEnv$ts_chronos_predict]
    L[12. Python executa<br/>ChronosPipeline.predict]
    M[13. Retorna para R<br/>predictions vetor numérico]
    N[14. evaluate calcula métricas<br/>SMAPE, R², MSE, MAE]
    O[15. Salva resultados<br/>save results, results/{series}/*.rdata]
    P[16. Script Python copia arquivo<br/>file.copy dataset_results → results/{model}]
    
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    O --> P
```

## Estrutura de Diretórios

```
llm-prediction/
├── .venv/                          # Ambiente virtual Python
│   └── lib/python3.12/site-packages/
│
├── scripts/                        # Scripts principais
│   ├── bootstrap.py               # Configuração inicial
│   ├── run_chronos.py             # Experimentos Chronos
│   ├── run_llama.py               # Experimentos Lag-Llama
│   ├── run_arima.py               # Experimentos ARIMA
│   ├── convert_results.py         # Conversão .rdata → CSV/JSON
│   ├── run_all_experiments.sh     # Execução completa
│   └── lib.py                     # Funções auxiliares
│
├── chronos/                        # Integração Chronos
│   ├── aws_chronos/               # Repositório clonado
│   ├── src/integrations/
│   │   ├── ts_chronos.py          # Implementação Python
│   │   └── ts_chronos.R           # Interface R
│   ├── requirements.txt           # Dependências base
│   └── README.md                  # Documentação específica
│
├── llama/                          # Integração Lag-Llama
│   ├── lag_llama/                 # Repositório clonado
│   ├── models/
│   │   └── lag-llama.ckpt         # Checkpoint do modelo
│   ├── src/integrations/
│   │   ├── ts_lag_llama.py        # Implementação Python
│   │   └── ts_lag_llama.R         # Interface R
│   └── requirements.txt           # Dependências base
│
├── datasets/                       # Dados e experimentos
│   ├── climate/
│   │   ├── input/
│   │   │   └── climate.csv        # Dados de entrada
│   │   ├── experiment.R           # Framework de experimento
│   │   ├── wf_arima.R             # Script ARIMA específico
│   │   ├── results/               # Resultados .rdata originais
│   │   │   ├── brazil_clima/
│   │   │   ├── china_clima/
│   │   │   └── ...
│   │   ├── graphics/              # Gráficos gerados
│   │   └── hyper/                 # Hiperparâmetros
│   ├── emissions/
│   ├── fertilizers/
│   ├── gdp/
│   └── pesticides/
│
├── results/                        # Resultados centralizados
│   ├── chronos/
│   │   ├── climate/
│   │   │   ├── *.rdata            # Cópia dos resultados
│   │   │   ├── climate_results.csv
│   │   │   └── climate_results.json
│   │   ├── emissions/
│   │   ├── fertilizers/
│   │   ├── gdp/
│   │   └── pesticides/
│   ├── lag_llama/
│   │   └── (mesma estrutura)
│   └── arima/
│       └── (mesma estrutura)
│
├── Dockerfile                      # Ambiente Docker
├── docker-compose.yml              # Orquestração Docker
└── README.md                       # Este arquivo
```

---

## Execução de Experimentos

### Opções de Execução

#### 1. Docker (Mais Simples)

```bash
# Executar TODOS os experimentos (Chronos + Lag-Llama + ARIMA)
docker-compose run --rm experiments

# Executar apenas Chronos
docker-compose run --rm experiments python3 scripts/run_chronos.py --device cpu

# Executar apenas Lag-Llama (zero-shot)
docker-compose run --rm experiments python3 scripts/run_llama.py --mode zero-shot

# Executar apenas ARIMA
docker-compose run --rm experiments python3 scripts/run_arima.py
```

#### 2. Python Direto (Mais Flexível)

```bash
# Todos os modelos, todos os datasets
./scripts/run_all_experiments.sh

# Chronos em todos datasets
python3 scripts/run_chronos.py --device cpu

# Chronos em datasets específicos
python3 scripts/run_chronos.py --datasets climate gdp --device cpu

# Lag-Llama zero-shot
python3 scripts/run_llama.py --mode zero-shot

# Lag-Llama fine-tuned (50 épocas)
python3 scripts/run_llama.py --mode fine-tuned --epochs 50

# ARIMA em todos datasets
python3 scripts/run_arima.py

# ARIMA em dataset específico
python3 scripts/run_arima.py --datasets climate
```

#### 3. R Direto (Apenas ARIMA)

```bash
# Via Rscript
cd datasets/climate
Rscript wf_arima.R

# Via Docker
docker-compose run --rm experiments Rscript datasets/climate/wf_arima.R
```

### Parâmetros Disponíveis

#### Chronos (`run_chronos.py`)

```bash
python3 scripts/run_chronos.py --help

Opções:
  --datasets       Lista de datasets (padrão: todos)
                   Exemplo: --datasets climate gdp
  
  --model          Variante do modelo (padrão: amazon/chronos-t5-small)
                   Opções: amazon/chronos-t5-small
                           amazon/chronos-t5-base
                           amazon/chronos-t5-large
  
  --device         Dispositivo de computação (padrão: cpu)
                   Opções: cpu, cuda, mps (Apple Silicon)
  
  --train-size     Observações para treino (padrão: 58)
  --test-size      Observações para teste (padrão: 5)
```

**Exemplo:**

```bash
# Chronos large em GPU, apenas climate
python3 scripts/run_chronos.py \
    --model amazon/chronos-t5-large \
    --device cuda \
    --datasets climate
```

#### Lag-Llama (`run_llama.py`)

```bash
python3 scripts/run_llama.py --help

Opções:
  --datasets       Lista de datasets (padrão: todos)
  
  --mode           Modo de operação (padrão: zero-shot)
                   Opções: zero-shot  - Usa modelo pré-treinado direto
                           fine-tuned - Fine-tuna antes de prever
  
  --epochs         Épocas de fine-tuning (padrão: 50)
                   Apenas para --mode fine-tuned
  
  --num-samples    Amostras para previsão probabilística (padrão: 100)
  
  --train-size     Observações para treino (padrão: 58)
  --test-size      Observações para teste (padrão: 5)
```

**Exemplos:**

```bash
# Zero-shot (mais rápido)
python3 scripts/run_llama.py --mode zero-shot

# Fine-tuned com 100 épocas
python3 scripts/run_llama.py \
    --mode fine-tuned \
    --epochs 100 \
    --datasets emissions

# Fine-tuned com mais amostras probabilísticas
python3 scripts/run_llama.py \
    --mode fine-tuned \
    --epochs 50 \
    --num-samples 200
```

#### ARIMA (`run_arima.py`)

```bash
python3 scripts/run_arima.py --help

Opções:
  --datasets       Lista de datasets (padrão: todos)
  --train-size     Observações para treino (padrão: 58)
  --test-size      Observações para teste (padrão: 5)
```

**Exemplo:**

```bash
# ARIMA em dataset específico
python3 scripts/run_arima.py --datasets gdp pesticides
```

### Tempo de Execução

| Modelo       | Modo       | Tempo por Dataset | Total (5 datasets) |
|--------------|------------|-------------------|--------------------|
| Chronos      | CPU        | 5-10 min          | 25-50 min          |
| Chronos      | GPU        | 2-5 min           | 10-25 min          |
| Lag-Llama    | Zero-shot  | 5-10 min          | 25-50 min          |
| Lag-Llama    | Fine-tuned | 10-20 min         | 50-100 min         |
| ARIMA        | -          | 3-5 min           | 15-25 min          |

**Total completo**: 30-90 minutos (todos os modelos, todos os datasets)

### Monitoramento da Execução

#### Logs em Tempo Real

```bash
# Ver progresso do Chronos
tail -f chronos_experiments.log

# Ver progresso do Lag-Llama
tail -f lag_llama_experiments.log
```

#### Verificar Progresso

```bash
# Contar arquivos .rdata gerados
find results -name "*.rdata" | wc -l
# Esperado: 225 (75 séries × 3 modelos)

# Verificar por modelo
ls -1 results/chronos/climate/*.rdata | wc -l  # Esperado: 9
ls -1 results/lag_llama/gdp/*.rdata | wc -l    # Esperado: 9
ls -1 results/arima/emissions/*.rdata | wc -l  # Esperado: 19
```

### Workflow de Experimentos

#### Função `run_ml()` - Núcleo dos Experimentos

Localização: `datasets/{dataset}/experiment.R`

**Assinatura:**

```r
run_ml(x, filename, base_model, train_size, test_size, 
       ro = TRUE, steps_ahead = 1, params = list())
```

**Parâmetros:**
- `x`: Série temporal (vetor numérico)
- `filename`: Nome do experimento (ex: "chronos_brazil_gdp")
- `base_model`: Objeto modelo (`ts_chronos()`, `ts_lag_llama()`, `ts_arima()`)
- `train_size`: Observações para treino
- `test_size`: Observações para teste
- `ro`: Se TRUE, executa rolling origin
- `steps_ahead`: Passos à frente para prever
- `params`: Lista de parâmetros customizados

**Fluxo interno:**

```r
run_ml <- function(x, filename, base_model, train_size, test_size, ...) {
  # 1. Cria objeto de experimento
  myexp <- wf_experiment(filename, base_model, train_size)
  myexp <- set_params(myexp, params)
  
  # 2. Treina o modelo
  myexp <- train(myexp, x)
  
  results <- NULL
  
  # 3. Rolling Origin (validação cross-temporal)
  for (j in 1:test_size) {
    result <- test(myexp, x, test_pos = train_size+1, test_size = j, 
                  steps_ahead = 1, ro = TRUE, img = (j==test_size))
    results <- rbind(results, result$df)
  }
  
  # 4. Steps Ahead (predição multi-passo)
  result <- test(myexp, x, test_pos = train_size+1, test_size = test_size, 
                steps_ahead = test_size, ro = FALSE, img = TRUE)
  results <- rbind(results, result$df)
  
  # 5. Salva resultados
  filename <- sprintf("results/%s/%s", country, result$name)
  save(results, file=sprintf("%s.rdata", filename))
}
```

#### Tipos de Experimentos Executados

**1. Rolling Origin (Validação Temporal)**

Simula previsão em tempo real movendo a janela de teste:

```
Dataset: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
train_size = 8, test_size = 2

Iteração 1: train=[1-8], test=[9],    predict=9
Iteração 2: train=[1-8], test=[9-10], predict=10
```

**Resultado**: 2 linhas no dataframe (uma por iteração)

**2. Steps Ahead (Predição Multi-passo)**

Prediz múltiplos passos de uma vez:

```
Dataset: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
train_size = 8, test_size = 2

Predição: train=[1-8], predict=[9, 10] (ambos de uma vez)
```

**Resultado**: 1 linha no dataframe com predição multi-passo

**Total por Série:**
- Rolling Origin: `test_size` linhas
- Steps Ahead: 1 linha
- **Total**: `test_size + 1` linhas por série

**Exemplo (climate, 9 séries, test_size=5)**:
- 9 séries × 6 experimentos = **54 registros**

---

## Estrutura de Resultados

### Localização dos Arquivos

#### Resultados Originais (durante experimento)

```
datasets/{dataset}/results/{series}/
├── chronos_{series}_sw-00_ts-norm-none_ts-aug-none.rdata
├── lagllama_{series}_sw-00_ts-norm-none_ts-aug-none.rdata
└── arima_{series}_sw-00_ts-norm-none_ts-aug-none.rdata
```

**Exemplo:**

```
datasets/climate/results/brazil_clima/
├── chronos_brazil_clima_sw-00_ts-norm-none_ts-aug-none.rdata
├── lagllama_brazil_clima_sw-00_ts-norm-none_ts-aug-none.rdata
└── arima_brazil_clima_sw-00_ts-norm-none_ts-aug-none.rdata
```

#### Resultados Centralizados (cópia automática)

```
results/{model}/{dataset}/
├── *.rdata                    # Cópias dos arquivos originais
├── {dataset}_results.csv      # Dados consolidados em CSV
└── {dataset}_results.json     # Dados consolidados em JSON
```

**Exemplo:**

```
results/
├── chronos/
│   ├── climate/
│   │   ├── chronos_brazil_clima_sw-00_ts-norm-none_ts-aug-none.rdata
│   │   ├── chronos_china_clima_sw-00_ts-norm-none_ts-aug-none.rdata
│   │   ├── ... (9 arquivos .rdata)
│   │   ├── climate_results.csv     # 54 registros
│   │   └── climate_results.json    # 54 registros
│   ├── emissions/
│   ├── fertilizers/
│   ├── gdp/
│   └── pesticides/
│
├── lag_llama/
│   └── (mesma estrutura)
│
└── arima/
    └── (mesma estrutura)
```

### Formato dos Arquivos

#### .rdata (Formato Nativo R)

Contém um objeto `results` (data.frame) com todas as métricas:

```r
# Carregar
load("results/chronos/climate/chronos_brazil_clima_sw-00_ts-norm-none_ts-aug-none.rdata")

# Visualizar
print(results)
#   full_name              country dataset model      test_size steps_ahead actual prediction smape_test r2_test ...
# 1 chronos_brazil_clima   brazil  clima   ts_chronos 1         1           1.54   1.537      0.2937     -Inf
# 2 chronos_brazil_clima   brazil  clima   ts_chronos 2         1           1.45   1.508      0.3404     -0.018
# ...
```

#### CSV (Formato Tabulado)

Arquivo consolidado com todos os experimentos do dataset:

```csv
dataset,country,model,mode,test_size,steps_ahead,rolling_origin,actual,prediction,error,smape_test,smape_train,r2_test,r2_train,...
climate,brazil,ts_chronos,default,1,1,True,1.54,1.537,0.003,0.29,2.14,-Inf,0.95,...
climate,brazil,ts_chronos,default,2,1,True,1.45,1.508,0.058,3.40,2.14,-0.018,0.95,...
climate,brazil,ts_chronos,default,3,1,True,1.15,1.432,0.282,12.38,2.14,-0.318,0.95,...
...
```

#### JSON (Formato Estruturado)

```json
[
  {
    "dataset": "climate",
    "country": "brazil",
    "model": "ts_chronos",
    "mode": "default",
    "test_size": 1,
    "steps_ahead": 1,
    "actual": 1.54,
    "prediction": 1.537,
    "smape_test": 0.2937,
    "r2_test": -Infinity,
    "smape_train": 2.14,
    "r2_train": 0.95
  }
]
```

### Colunas dos Resultados

#### Identificação
- `dataset`: Nome do dataset (climate, emissions, etc.)
- `country`: Série específica (brazil_clima, china_gdp, etc.)
- `model`: Modelo usado (ts_chronos, ts_lag_llama, ts_arima)
- `mode`: Modo de operação (default, zero_shot, fine_tuned)
- `full_name`: Nome completo do experimento

#### Configuração
- `window_size`: Tamanho da janela deslizante (0 = sem janela)
- `input_size`: Tamanho da entrada para o modelo
- `train_size`: Observações usadas para treino
- `test_size`: Posição do teste (1, 2, 3, ...)
- `steps_ahead`: Número de passos preditos (1 = rolling origin, N = steps ahead)
- `preprocess`: Pré-processamento aplicado (ts_norm_none, etc.)
- `augment`: Augmentação aplicada (ts_aug_none, etc.)
- `epochs`: Épocas de treinamento (apenas Lag-Llama fine-tuned)

#### Resultados
- `actual`: Valor real observado
- `prediction`: Valor predito pelo modelo
- `error`: Diferença (prediction - actual)

#### Métricas
- `smape_train`: SMAPE no conjunto de treino (%)
- `smape_test`: SMAPE no conjunto de teste (%)
- `r2_train`: R² no conjunto de treino
- `r2_test`: R² no conjunto de teste
- `mse`: Mean Squared Error
- `mae`: Mean Absolute Error

### Script de Conversão

#### `convert_results.py` - .rdata → CSV/JSON

**Importante**: Este script **NÃO executa experimentos**. Apenas converte arquivos existentes.

**Como funciona:**

```python
def convert_results(results_dir, models):
    for model in ['chronos', 'lag_llama', 'arima']:
        model_dir = results_dir / model
        
        for dataset_dir in model_dir.iterdir():  # climate, emissions, etc.
            dataset_name = dataset_dir.name
            
            # 1. Encontra TODOS os .rdata files
            rdata_files = list(dataset_dir.glob("*.rdata"))
            
            # 2. Converte cada arquivo usando R
            all_data = []
            for rdata_file in rdata_files:
                data = rdata_to_dict(rdata_file)  # Usa Rscript + jsonlite
                all_data.extend(data)
            
            # 3. Salva CSV
            csv_file = dataset_dir / f"{dataset_name}_results.csv"
            save_as_csv(all_data, csv_file)
            
            # 4. Salva JSON
            json_file = dataset_dir / f"{dataset_name}_results.json"
            save_as_json(all_data, json_file)
```

**Executar conversão:**

```bash
# Converter todos os modelos
python3 scripts/convert_results.py

# Converter modelo específico
python3 scripts/convert_results.py --models chronos

# Ver progresso
python3 scripts/convert_results.py
# ============================================================
# Convertendo resultados do chronos
# ============================================================
# Processando dataset: climate
#   Lendo: chronos_brazil_clima_...
#   ...
# CSV salvo: results/chronos/climate/climate_results.csv (54 registros)
# JSON salvo: results/chronos/climate/climate_results.json (54 registros)
```

### Contagem de Arquivos

| Tipo      | Por Dataset | Por Modelo | Total       |
|-----------|-------------|------------|-------------|
| .rdata    | 9-29 files  | 75 files   | **225**     |
| CSV       | 1 file      | 5 files    | **15**      |
| JSON      | 1 file      | 5 files    | **15**      |
| **Total** | -           | -          | **255**     |

**Tamanhos:**
- **.rdata**: ~400-900 bytes cada (~150 KB total)
- **CSV**: ~8-30 KB por dataset (~300 KB total)
- **JSON**: ~20-70 KB por dataset (~800 KB total)
- **Total**: ~1.25 MB de resultados

---

## Análise de Resultados

### Carregar Resultados

#### Em Python (pandas)

```python
import pandas as pd
import json

# Carregar CSV
chronos_climate = pd.read_csv('results/chronos/climate/climate_results.csv')
llama_climate = pd.read_csv('results/lag_llama/climate/climate_results.csv')
arima_climate = pd.read_csv('results/arima/climate/climate_results.csv')

# Visualizar
print(chronos_climate.head())
print(chronos_climate.describe())

# Carregar JSON
with open('results/chronos/climate/climate_results.json') as f:
    data = json.load(f)
    print(f"Total de registros: {len(data)}")
```

#### Em R

```r
# Carregar .rdata
load("results/chronos/climate/chronos_brazil_clima_sw-00_ts-norm-none_ts-aug-none.rdata")
print(results)
summary(results)

# Carregar CSV
chronos_climate <- read.csv("results/chronos/climate/climate_results.csv")
head(chronos_climate)

# Carregar JSON
library(jsonlite)
data <- fromJSON("results/chronos/climate/climate_results.json")
str(data)
```

### Análises Comuns

#### 1. Comparar Modelos

**Python:**

```python
import pandas as pd

# Carregar todos os resultados
chronos = pd.read_csv('results/chronos/climate/climate_results.csv')
llama = pd.read_csv('results/lag_llama/climate/climate_results.csv')
arima = pd.read_csv('results/arima/climate/climate_results.csv')

# Filtrar apenas rolling origin
chronos_ro = chronos[chronos['steps_ahead'] == 1]
llama_ro = llama[llama['steps_ahead'] == 1]
arima_ro = arima[arima['steps_ahead'] == 1]

# Comparar SMAPE médio por país
comparison = pd.DataFrame({
    'Chronos': chronos_ro.groupby('country')['smape_test'].mean(),
    'Lag-Llama': llama_ro.groupby('country')['smape_test'].mean(),
    'ARIMA': arima_ro.groupby('country')['smape_test'].mean()
})

print(comparison.sort_values('Chronos'))

# Melhor modelo por país
best_model = comparison.idxmin(axis=1)
print("\nMelhor modelo por país:")
print(best_model)
```

**R:**

```r
# Carregar resultados
chronos <- read.csv("results/chronos/climate/climate_results.csv")
llama <- read.csv("results/lag_llama/climate/climate_results.csv")
arima <- read.csv("results/arima/climate/climate_results.csv")

# Filtrar rolling origin
chronos_ro <- chronos[chronos$steps_ahead == 1, ]
llama_ro <- llama[llama$steps_ahead == 1, ]
arima_ro <- arima[arima$steps_ahead == 1, ]

# SMAPE médio por país
library(dplyr)
comparison <- data.frame(
  country = unique(chronos_ro$country),
  Chronos = tapply(chronos_ro$smape_test, chronos_ro$country, mean),
  LagLlama = tapply(llama_ro$smape_test, llama_ro$country, mean),
  ARIMA = tapply(arima_ro$smape_test, arima_ro$country, mean)
)

print(comparison)

# Melhor modelo
comparison$best <- apply(comparison[, -1], 1, function(x) names(which.min(x)))
print(comparison)
```

#### 2. Análise por Dataset

```python
import pandas as pd
import glob

# Carregar todos os datasets de um modelo
chronos_files = glob.glob('results/chronos/*/*.csv')
all_chronos = pd.concat([pd.read_csv(f) for f in chronos_files])

# SMAPE médio por dataset
by_dataset = all_chronos.groupby('dataset').agg({
    'smape_test': ['mean', 'std', 'min', 'max'],
    'r2_test': ['mean', 'std']
})

print(by_dataset)
```

#### 3. Visualização

**Python (matplotlib):**

```python
import pandas as pd
import matplotlib.pyplot as plt

# Carregar dados
chronos = pd.read_csv('results/chronos/climate/climate_results.csv')

# Filtrar rolling origin
ro = chronos[chronos['steps_ahead'] == 1]

# Plot SMAPE por posição de teste
plt.figure(figsize=(12, 6))
for country in ro['country'].unique():
    country_data = ro[ro['country'] == country]
    plt.plot(country_data['test_size'], country_data['smape_test'], 
             marker='o', label=country)

plt.xlabel('Posição do Teste')
plt.ylabel('SMAPE (%)')
plt.title('Chronos: SMAPE por Posição de Teste')
plt.legend()
plt.grid(True)
plt.savefig('chronos_smape_by_position.png')
plt.show()
```

**R (ggplot2):**

```r
library(ggplot2)

# Carregar dados
chronos <- read.csv("results/chronos/climate/climate_results.csv")

# Filtrar rolling origin
ro <- chronos[chronos$steps_ahead == 1, ]

# Plot
ggplot(ro, aes(x = test_size, y = smape_test, color = country, group = country)) +
  geom_line() +
  geom_point() +
  labs(
    title = "Chronos: SMAPE por Posição de Teste",
    x = "Posição do Teste",
    y = "SMAPE (%)"
  ) +
  theme_minimal()

ggsave("chronos_smape_by_position.png", width = 12, height = 6)
```

#### 4. Estatísticas Descritivas

```python
import pandas as pd

chronos = pd.read_csv('results/chronos/climate/climate_results.csv')

# Por teste (rolling origin vs steps ahead)
print("Rolling Origin:")
print(chronos[chronos['steps_ahead'] == 1].describe())

print("\nSteps Ahead:")
print(chronos[chronos['steps_ahead'] > 1].describe())

# Melhores/piores predições
print("\nTop 5 melhores (menor SMAPE):")
print(chronos.nsmallest(5, 'smape_test')[['country', 'test_size', 'smape_test']])

print("\nTop 5 piores (maior SMAPE):")
print(chronos.nlargest(5, 'smape_test')[['country', 'test_size', 'smape_test']])
```

---

## Integração R-Python

### Visão Geral

A integração usa **reticulate** para permitir que:
- **R**: Orquestre experimentos usando daltoolbox/tspredit
- **Python**: Execute os modelos LLM (Chronos, Lag-Llama)
- **Comunicação bidirecional**: R chama Python, Python retorna para R

### Fluxo de Chamadas

```mermaid
flowchart TD
    A[1. Script Python<br/>run_chronos.py]
    B[2. Rscript -e 'R_CODE']
    C[3. Carrega bibliotecas R<br/>library daltoolbox<br/>library tspredit<br/>library reticulate]
    D[4. Configura ambiente Python<br/>Sys.setenv RETICULATE_PYTHON]
    E[5. Source integração R<br/>source ts_chronos.R]
    F[6. Carrega módulo Python<br/>reticulate::source_python ts_chronos.py]
    G[7. Source experiment.R do dataset<br/>source datasets/climate/experiment.R]
    H[8. Para cada série<br/>model ← ts_chronos<br/>run_ml x, filename, model, train_size, test_size]
    I[9. run_ml chama<br/>wf_experiment → train → test]
    J[10. test chama predict<br/>predict model, x, steps_ahead=1]
    K[11. predict.ts_chronos método S3<br/>- Converte dados para DataFrame<br/>- Chama .GlobalEnv$ts_chronos_predict]
    L[12. Python executa<br/>ChronosPipeline.predict]
    M[13. Retorna para R<br/>predictions vetor numérico]
    N[14. evaluate calcula métricas<br/>SMAPE, R², MSE, MAE]
    O[15. Salva resultados<br/>save results, results/{series}/*.rdata]
    P[16. Script Python copia arquivo<br/>file.copy dataset_results → results/{model}]
    
    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    H --> I
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    O --> P
```

### Configuração Crítica do reticulate

#### Problema Comum: Segmentation Fault

**Causa**: `library(reticulate)` carregado **antes** de configurar `RETICULATE_PYTHON`

**Solução**: Sempre configurar a variável de ambiente **primeiro**:

```r
# ❌ ERRADO: carregar no topo do arquivo
library(reticulate)
Sys.setenv(RETICULATE_PYTHON = venv_python)  # Tarde demais!

# ✅ CORRETO: configurar ANTES de carregar
Sys.setenv(RETICULATE_PYTHON = venv_python)
library(reticulate)  # Agora usa o Python correto
```

#### Implementação em `load_python_module()`

```r
load_python_module <- function(obj) {
  # 1. Encontra a raiz do projeto
  project_root <- getwd()
  while (!file.exists(file.path(project_root, ".venv", "bin", "python")) && 
         project_root != "/") {
    project_root <- dirname(project_root)
  }
  
  venv_python <- file.path(project_root, ".venv", "bin", "python")
  
  # 2. Define ANTES de carregar reticulate
  if (file.exists(venv_python)) {
    Sys.setenv(RETICULATE_PYTHON = venv_python)
  } else {
    warning("venv não encontrado, usando Python do sistema")
    Sys.setenv(RETICULATE_PYTHON = Sys.which("python3"))
  }
  
  # 3. AGORA carrega reticulate
  if (!requireNamespace("reticulate", quietly = TRUE)) {
    stop("Pacote 'reticulate' é necessário. Instale com: install.packages('reticulate')")
  }
  library(reticulate)
  
  # 4. Carrega o módulo Python
  tryCatch({
    reticulate::source_python(CHRONOS_PYTHON_SCRIPT, envir = .GlobalEnv)
    obj$python_loaded <- TRUE
    message("Módulo Python carregado com sucesso")
  }, error = function(e) {
    stop(sprintf("Falha ao carregar módulo Python: %s", e$message))
  })
  
  return(obj)
}
```

### Métodos S3 Implementados

#### Para Chronos

```r
# Constructor
ts_chronos <- function(model = "amazon/chronos-t5-small", device = "cpu") {
  obj <- list(
    model_type = "chronos",
    model_variant = model,
    device = device,
    model = NULL,
    python_loaded = FALSE,
    fitted = FALSE,
    train_data = NULL
  )
  class(obj) <- c("ts_chronos", "ts_reg", "list")
  return(obj)
}

# Fitting (no-op para modelo pré-treinado)
fit.ts_chronos <- function(obj, x, y = NULL, ...) {
  if (!obj$python_loaded) {
    obj <- load_python_module(obj)
  }
  obj$train_data <- as.vector(x)
  obj$fitted <- TRUE
  return(obj)
}

# Predição
predict.ts_chronos <- function(object, x, y = NULL, steps_ahead = NULL, ...) {
  # Extrai steps_ahead
  if (is.null(steps_ahead)) {
    parent_call <- sys.call(-1)
    if (!is.null(parent_call) && "steps_ahead" %in% names(parent_call)) {
      steps_ahead <- eval(parent_call$steps_ahead, parent.frame())
    }
  }
  if (is.null(steps_ahead)) steps_ahead <- 1
  
  # Converte dados
  if (is.matrix(x) || is.data.frame(x)) {
    if (nrow(x) > 0) {
      x <- as.numeric(x[nrow(x), ])
    }
  }
  
  if (length(x) == 1 && !is.null(object$train_data)) {
    x <- as.vector(object$train_data)
  }
  
  x <- as.vector(x)
  
  # Chama Python
  df_test <- data.frame(value = x)
  target <- "value"
  
  pred_df <- .GlobalEnv$ts_chronos_predict(
    object$model, 
    df_test, 
    target, 
    as.integer(steps_ahead)
  )
  
  return(as.numeric(pred_df[[1]]))
}

# Avaliação
evaluate.ts_chronos <- function(object, y_true, y_pred, ...) {
  smape <- mean(abs(y_pred - y_true) / ((abs(y_true) + abs(y_pred)) / 2))
  ss_res <- sum((y_true - y_pred)^2)
  ss_tot <- sum((y_true - mean(y_true))^2)
  r2 <- 1 - (ss_res / ss_tot)
  
  return(list(
    smape = smape,
    R2 = r2,
    mse = mean((y_true - y_pred)^2),
    mae = mean(abs(y_true - y_pred))
  ))
}
```

#### Para Lag-Llama

Similar ao Chronos, mas com parâmetro adicional `zero_shot`:

```r
ts_lag_llama <- function(zero_shot = TRUE) {
  obj <- list(
    model_type = "lag_llama",
    python_loaded = FALSE,
    fitted = FALSE,
    train_data = NULL,
    zero_shot = zero_shot
  )
  class(obj) <- c("ts_lag_llama", "list")
  return(obj)
}

fit.ts_lag_llama <- function(obj, x, y = NULL, ...) {
  if (!obj$python_loaded) {
    obj <- load_python_module(obj)
  }
  obj$train_data <- as.vector(x)
  obj$fitted <- TRUE
  return(obj)
}

predict.ts_lag_llama <- function(object, x, y = NULL, steps_ahead = NULL, ...) {
  # Similar ao Chronos, mas chama ts_lag_llama_predict
  # com parâmetro zero_shot
  
  predictions <- .GlobalEnv$ts_lag_llama_predict(
    dataset = x,
    steps_ahead = as.integer(steps_ahead),
    epochs = as.integer(50),
    zs = as.logical(object$zero_shot),
    num_samples = as.integer(100)
  )
  
  pred_mean <- predictions[[1]]$mean
  return(as.numeric(pred_mean))
}

evaluate.ts_lag_llama <- function(object, y_true, y_pred, ...) {
  # Idêntico ao evaluate.ts_chronos
  smape <- mean(abs(y_pred - y_true) / ((abs(y_true) + abs(y_pred)) / 2))
  ss_res <- sum((y_true - y_pred)^2)
  ss_tot <- sum((y_true - mean(y_true))^2)
  r2 <- 1 - (ss_res / ss_tot)
  
  return(list(
    smape = smape,
    R2 = r2,
    mse = mean((y_true - y_pred)^2),
    mae = mean(abs(y_true - y_pred))
  ))
}
```

### Passagem de Parâmetros R ↔ Python

#### De R para Python

```r
# R chama
predictions <- .GlobalEnv$ts_lag_llama_predict(
  dataset = x,                    # vetor numérico
  steps_ahead = as.integer(3),    # convertido para int
  epochs = as.integer(50),
  dataset_info = list(start="1970-01-01", frequency="M"),  # dict
  zs = as.logical(TRUE),          # bool
  num_samples = as.integer(100)
)
```

#### Python recebe

```python
def ts_lag_llama_predict(
    dataset: Union[np.ndarray, List],  # Convertido automaticamente
    steps_ahead: int = 1,
    epochs: int = 50,
    dataset_info: Optional[Dict[str, str]] = None,
    zs: bool = False,
    num_samples: int = 100,
) -> List:
    # dataset já é numpy array ou list
    # Returns: List de objetos forecast com atributo 'mean'
```

#### De Python para R

```python
# Python retorna
return [forecast_object]  # forecast_object.mean = np.array([...])
```

```r
# R recebe
predictions <- # lista com 1 elemento
pred_mean <- predictions[[1]]$mean  # extrai mean
result <- as.numeric(pred_mean)     # converte para vetor R
```

---

## Fluxo Completo de Dados

### Fluxograma Geral

```mermaid
flowchart TD
    A[Bootstrap<br/>uma vez]
    B1[run_chronos.py<br/>10-30 min]
    B2[run_llama.py<br/>10-30 min]
    B3[run_arima.py<br/>5-20 min]
    
    C[Integração R-Python reticulate]
    C1[ts_chronos.R<br/>ts_chronos.py]
    C2[ts_lag_llama.R<br/>ts_lag_llama.py]
    C3[ts_arima<br/>nativo R]
    
    D[Framework daltoolbox + tspredit<br/>experiment.R: run_ml → train → test → evaluate]
    E[Resultados Originais em datasets/<br/>datasets/{dataset}/results/{series}/*.rdata<br/>225 arquivos]
    F[Resultados Centralizados em results/<br/>results/{model}/{dataset}/*.rdata<br/>225 arquivos]
    G[Resultados CSV/JSON em results/<br/>results/{model}/{dataset}/{dataset}_results.csv,json<br/>15 CSV + 15 JSON = 30 arquivos]
    
    A --> B1 & B2 & B3
    B1 --> C1
    B2 --> C2
    B3 --> C3
    C1 & C2 & C3 --> C
    C --> D
    D --> E
    E -->|cópia automática<br/>durante experimento| F
    F -->|python3 scripts/convert_results.py| G
    
    style A fill:#e1f5e1
    style G fill:#e1e5f5
```

### Exemplo Completo: Série "brazil_clima"

#### Fase 1: Bootstrap (uma vez, 30-60 min)

```bash
$ python3 scripts/bootstrap.py

🔍 Verificando Pré-requisitos...
✅ Python 3.12 detectado
✅ pip encontrado
✅ R encontrado
✅ git encontrado

📦 Criando Ambiente Virtual...
Criando novo venv com Python 3.12.10...

📥 Instalando Chronos...
✅ Chronos instalado com sucesso!

📥 Instalando Lag-Llama...
✅ Lag-Llama instalado com sucesso!

🔽 Baixando Modelos...
✅ Modelo Lag-Llama baixado com sucesso!

📦 Instalando Pacotes R...
✅ Pacotes R instalados com sucesso!

✅ Bootstrap Completo!
```

#### Fase 2: Executar Experimento Chronos

```bash
$ python3 scripts/run_chronos.py --device cpu

============================================================
Executando experimentos Chronos usando interface R
============================================================
Modelo: amazon/chronos-t5-small
Dispositivo: cpu
Datasets: climate, emissions, fertilizers, gdp, pesticides
============================================================
```

**Processamento interno para brazil_clima:**

```
[Python] Construindo código R...
[Python] Executando: Rscript --vanilla -e "R_CODE"

[R] Anexando pacote: 'daltoolbox'
[R] Processando: climate - brazil_clima
[R] Modelo ajustado com 58 observações

[R] → Python: Carregando ts_chronos.py...
[Python] 2025-11-19 10:06:15 - Carregando modelo Chronos: amazon/chronos-t5-small
[Python] 2025-11-19 10:06:16 - Modelo carregado com sucesso

[R] Executando teste rolling origin 1/5...
[R] → Python: predict(model, x=matrix[1,58], steps_ahead=1)
[Python] 2025-11-19 10:06:16 - Gerando previsão para 1 passo à frente
[R] ← Python: [1.537]
[R] Real: 1.54, Predito: 1.537, SMAPE: 0.29%

[R] Executando teste rolling origin 2/5...
[R] Real: 1.45, Predito: 1.508, SMAPE: 3.40%

[R] ... (testes 3, 4, 5)

[R] Executando teste steps ahead (prevendo 5 passos)...
[R] → Python: predict(..., steps_ahead=5)
[R] ← [1.537, 1.508, 1.432, 1.451, 1.373]

[R] Salvando resultados...
[R] save(results, "datasets/climate/results/brazil_clima/chronos_brazil_clima_sw-00_ts-norm-none_ts-aug-none.rdata")
✅ Arquivo salvo: 6 linhas (5 rolling origin + 1 steps ahead)

[Python] Copiando para diretório centralizado...
✅ Concluído: brazil_clima - 1 arquivo(s) de resultado copiado(s)
```

#### Fase 3: Converter Resultados

```bash
$ python3 scripts/convert_results.py

============================================================
Convertendo resultados do chronos
============================================================

Processando dataset: climate
  Lendo: chronos_brazil_clima_sw-00_ts-norm-none_ts-aug-none.rdata
  Lendo: chronos_canada_clima_sw-00_ts-norm-none_ts-aug-none.rdata
  ...

CSV salvo: results/chronos/climate/climate_results.csv (54 registros)
JSON salvo: results/chronos/climate/climate_results.json (54 registros)
```

#### Fase 4: Analisar Resultados

```python
import pandas as pd

# Carregar
df = pd.read_csv("results/chronos/climate/climate_results.csv")

# Analisar
print(df[df['country'] == 'brazil'].describe())

# SMAPE médio
print(f"SMAPE médio: {df['smape_test'].mean():.2f}%")
```

---

## Troubleshooting

### Problemas de Instalação

#### 1. Versão do Python muito antiga

**Sintoma:**
```
ERRO: Python 3.7 detectado. Python 3.8+ necessário.
```

**Solução:**
```bash
# Verificar versão
python3 --version

# Instalar Python 3.12
# macOS:
brew install python@3.12

# Linux:
sudo apt install python3.12 python3.12-venv

# Executar com versão específica
python3.12 scripts/bootstrap.py
```

#### 2. Pandas incompatível com Python 3.13

**Sintoma:**
```
error: too few arguments to function call, expected 6, have 5
_PyLong_AsByteArray(...)
```

**Causa:** Pandas 2.1.4 não suporta Python 3.13

**Solução:**
```bash
# Instalar pandas >= 2.2.0 antes de outras dependências
.venv/bin/pip install --upgrade "pandas>=2.2.0"
```

#### 3. Pacotes R não compilam

**Sintoma:**
```
ERRO: compilation failed for package 'daltoolbox'
```

**Solução:**
```bash
# Instalar dependências de compilação (Linux)
sudo apt install build-essential gfortran libcurl4-openssl-dev libssl-dev libxml2-dev

# Instalar dependências de compilação (macOS)
brew install gcc gfortran

# Tentar novamente
R
> remotes::install_github("cefet-rj-dal/daltoolbox")
```

### Problemas de Execução

#### 4. Reticulate Segmentation Fault

**Sintoma:**
```
sh: line 1: 74087 Segmentation fault: 11  '/path/.venv/bin/python'
Erro 139 ao executar python
```

**Causa:** `library(reticulate)` carregado antes de configurar `RETICULATE_PYTHON`

**Solução:**
```r
# ❌ ERRADO
library(reticulate)
Sys.setenv(RETICULATE_PYTHON = venv_python)

# ✅ CORRETO
Sys.setenv(RETICULATE_PYTHON = venv_python)
library(reticulate)
```

**Onde corrigir:** Em `load_python_module()` nas integrações R

#### 5. "steps_ahead must be specified"

**Sintoma:**
```
Erro: 'steps_ahead' deve ser especificado para predições Lag-Llama
```

**Causa:** S3 dispatch do R não passa `steps_ahead` corretamente

**Solução:** Já implementada na extração manual do parâmetro:

```r
predict.ts_lag_llama <- function(object, x, steps_ahead = NULL, ...) {
  # Tenta extrair de múltiplas fontes
  if (is.null(steps_ahead)) {
    parent_call <- sys.call(-1)
    if ("steps_ahead" %in% names(parent_call)) {
      steps_ahead <- eval(parent_call$steps_ahead, parent.frame())
    }
  }
  
  # Default para rolling origin
  if (is.null(steps_ahead)) {
    steps_ahead <- 1
  }
}
```

#### 6. ModuleNotFoundError: No module named 'torch'

**Sintoma:**
```
ModuleNotFoundError: No module named 'torch'
```

**Causa:** R usando Python errado (system em vez de venv)

**Solução:**
```r
# Verificar qual Python o R está usando
library(reticulate)
py_config()

# Deve mostrar:
# python:         /path/to/.venv/bin/python

# Se estiver errado, verificar RETICULATE_PYTHON
Sys.getenv("RETICULATE_PYTHON")

# Configurar manualmente (se necessário)
Sys.setenv(RETICULATE_PYTHON = "/path/to/.venv/bin/python")
```

#### 7. Erro de API do Chronos: "unexpected keyword argument 'context'"

**Sintoma:**
```
ChronosPipeline.predict() got an unexpected keyword argument 'context'
```

**Causa:** API do Chronos mudou

**Solução:** Já corrigido em `ts_chronos.py`:

```python
# ❌ API antiga
forecast = self.pipeline.predict(
    context=self.context_series,
    ...
)

# ✅ API atual
forecast = self.pipeline.predict(
    inputs=self.context_series,
    ...
)
```

#### 8. Diretórios de resultados não criados

**Sintoma:**
```
QuartzBitmap_Output - unable to open file 'graphics/china_gdp/...'
```

**Causa:** `create_directories()` usa nome extraído incorretamente

**Solução:** Já corrigido em `experiment.R`:

```r
# ✅ CORRETO: usar series_name completo
create_directories(series_name)  # Cria graphics/china_gdp/
```

### Problemas de Resultados

#### 9. Resultados não foram gerados

**Verificar:**

```bash
# 1. Verificar arquivos .rdata originais
ls -la datasets/climate/results/brazil_clima/

# 2. Verificar arquivos .rdata centralizados
ls -la results/chronos/climate/

# 3. Verificar logs de erro
cat chronos_experiments.log
```

**Causas comuns:**
- Dataset muito curto (< 63 observações) → Já implementado ajuste automático 80/20
- Erro no modelo Python → Verificar logs
- Erro na integração R-Python → Verificar `RETICULATE_PYTHON`

#### 10. CSV/JSON não foram gerados

**Solução:**

```bash
# Executar conversão manualmente
python3 scripts/convert_results.py

# Verificar se .rdata existem
find results -name "*.rdata" | wc -l  # Deve ser 225

# Se .rdata existem mas CSV não foram gerados, verificar erros
python3 scripts/convert_results.py 2>&1 | tee conversion_errors.log
```

---

## Referência de Comandos

### Setup Inicial

```bash
# Instalação completa
python3 scripts/bootstrap.py

# Verificar instalação
.venv/bin/python -c "import torch; import gluonts; print('OK')"
Rscript -e "library(daltoolbox); library(tspredit); cat('OK\n')"

# Docker
docker-compose build
```

### Executar Experimentos

```bash
# Todos os experimentos (sequencial)
./scripts/run_all_experiments.sh

# Individual
python3 scripts/run_chronos.py --device cpu
python3 scripts/run_llama.py --mode zero-shot
python3 scripts/run_arima.py

# Dataset específico
python3 scripts/run_chronos.py --datasets climate --device cpu
python3 scripts/run_llama.py --datasets gdp pesticides --mode fine-tuned --epochs 100

# Docker
docker-compose run --rm experiments
docker-compose run --rm experiments python3 scripts/run_chronos.py
```

### Converter Resultados

```bash
# Todos os modelos
python3 scripts/convert_results.py

# Modelo específico
python3 scripts/convert_results.py --models chronos
python3 scripts/convert_results.py --models lag_llama arima
```

### Verificar Resultados

```bash
# Contar arquivos
find results -name "*.rdata" | wc -l  # Esperado: 225
find results -name "*.csv" | wc -l    # Esperado: 15
find results -name "*.json" | wc -l   # Esperado: 15

# Listar por modelo
for model in chronos lag_llama arima; do
  echo "$model:"
  for dataset in climate emissions fertilizers gdp pesticides; do
    csv="results/$model/$dataset/${dataset}_results.csv"
    if [ -f "$csv" ]; then
      records=$(tail -n +2 "$csv" | wc -l)
      echo "  $dataset: $records registros"
    fi
  done
done

# Ver estrutura
tree results/
ls -R results/
```

### Limpar e Reexecutar

```bash
# Remover todos os resultados
rm -rf results/chronos/* results/lag_llama/* results/arima/*
rm -rf datasets/*/results/* datasets/*/graphics/* datasets/*/hyper/*

# Remover instalações (reset completo)
rm -rf .venv/ chronos/aws_chronos/ llama/lag_llama/ llama/models/

# Reinstalar
python3 scripts/bootstrap.py

# Reexecutar
./scripts/run_all_experiments.sh
```

### Análise em R

```r
# Carregar resultados
load("results/chronos/climate/chronos_brazil_clima_sw-00_ts-norm-none_ts-aug-none.rdata")
print(results)
summary(results)

# Métricas
mean(results$smape_test)  # SMAPE médio
mean(results$r2_test)     # R² médio

# CSV
df <- read.csv("results/chronos/climate/climate_results.csv")
aggregate(smape_test ~ country, data = df, FUN = mean)

# Visualização
library(ggplot2)
ggplot(results, aes(x=test_size, y=smape_test)) +
  geom_line() +
  geom_point() +
  labs(title="SMAPE vs Posição do Teste")
```

### Análise em Python

```python
import pandas as pd
import json

# Carregar CSV
df = pd.read_csv("results/chronos/climate/climate_results.csv")
print(df.describe())

# Estatísticas por país
print(df.groupby('country')['smape_test'].agg(['mean', 'std', 'min', 'max']))

# Carregar JSON
with open("results/chronos/climate/climate_results.json") as f:
    data = json.load(f)
    print(f"Total: {len(data)} registros")

# Comparar modelos
chronos = pd.read_csv("results/chronos/climate/climate_results.csv")
llama = pd.read_csv("results/lag_llama/climate/climate_results.csv")
arima = pd.read_csv("results/arima/climate/climate_results.csv")

comparison = pd.DataFrame({
    'Chronos': chronos.groupby('country')['smape_test'].mean(),
    'Lag-Llama': llama.groupby('country')['smape_test'].mean(),
    'ARIMA': arima.groupby('country')['smape_test'].mean()
})
print(comparison)
```

---

## Detalhes Técnicos Avançados

### Métodos S3 Implementados

#### Para ts_chronos

```r
ts_chronos()                  # Constructor
fit.ts_chronos()             # Fitting (no-op para pré-treinado)
predict.ts_chronos()         # Predição
evaluate.ts_chronos()        # Cálculo de métricas
print.ts_chronos()           # Visualização
summary.ts_chronos()         # Resumo do modelo
```

#### Para ts_lag_llama

```r
ts_lag_llama()               # Constructor
fit.ts_lag_llama()          # Fitting (armazena train_data e zero_shot)
predict.ts_lag_llama()      # Predição (zero-shot ou fine-tuned)
evaluate.ts_lag_llama()     # Cálculo de métricas
print.ts_lag_llama()        # Visualização
summary.ts_lag_llama()      # Resumo do modelo
```

### Estrutura dos Objetos de Modelo

#### ts_chronos

```r
obj <- list(
  model_type = "chronos",
  model_variant = "amazon/chronos-t5-small",
  device = "cpu",
  model = NULL,              # Pipeline Chronos (Python)
  python_loaded = FALSE,     # Flag de carregamento
  fitted = FALSE,            # Flag de treinamento
  train_data = NULL          # Dados de treino
)
class(obj) <- c("ts_chronos", "ts_reg", "list")
```

#### ts_lag_llama

```r
obj <- list(
  model_type = "lag_llama",
  python_loaded = FALSE,
  fitted = FALSE,
  train_data = NULL,
  zero_shot = TRUE          # Modo de operação
)
class(obj) <- c("ts_lag_llama", "list")
```

### Configuração de Caminhos Python

**Arquivo:** `llama/src/integrations/ts_lag_llama.py`

```python
from pathlib import Path
import sys

FILE_PATH = Path(__file__)
# FILE_PATH = llama/src/integrations/ts_lag_llama.py

MODEL_PATH = (FILE_PATH.parent.parent.parent / "models" / "lag-llama.ckpt").resolve()
# MODEL_PATH = llama/models/lag-llama.ckpt

# Adiciona ao Python path
NORMALIZED_PATH = FILE_PATH.parent.parent.parent.resolve()
# NORMALIZED_PATH = llama/

sys.path.append(str(NORMALIZED_PATH))

# Adiciona diretório lag_llama para imports
LAG_LLAMA_PATH = NORMALIZED_PATH / "lag_llama"
sys.path.insert(0, str(LAG_LLAMA_PATH))

# Agora pode importar
from lag_llama.gluon.estimator import LagLlamaEstimator
```

### Detecção Automática de Dispositivo

```python
def get_device() -> str:
    import torch
    
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return "mps"  # Apple Silicon
    else:
        return "cpu"
```

### Ajuste Adaptativo de Train/Test Size

```r
# Para séries com < 63 observações
if (length(x) < 63) {
  # Usa divisão 80/20
  adjusted_train_size <- floor(length(x) * 0.8)
  adjusted_test_size <- length(x) - adjusted_train_size
} else {
  # Usa valores padrão
  adjusted_train_size <- 58
  adjusted_test_size <- 5
}
```

**Exemplos:**
- GDP (54 obs): train=43, test=11
- Pesticides (33 obs): train=26, test=7
- Climate (63 obs): train=58, test=5 (padrão)

### Sumário de Contagens

#### Estrutura dos Datasets

| Dataset       | Séries | Observações | Train | Test | Ajustado?  |
|---------------|--------|-------------|-------|------|------------|
| climate       | 9      | 63          | 58    | 5    | Não        |
| emissions     | 19     | 61          | 56    | 5    | Sim        |
| fertilizers   | 29     | 62          | 57    | 5    | Sim        |
| gdp           | 9      | 54          | 43    | 11   | Sim (80/20)|
| pesticides    | 9      | 33          | 26    | 7    | Sim (80/20)|
| **Total**     | **75** | -           | -     | -    | -          |

#### Contagem de Experimentos

| Experimento  | Por Série         | Total (75 séries) |
|--------------|-------------------|-------------------|
| Rolling Orig | test_size linhas  | ~375              |
| Steps Ahead  | 1 linha           | 75                |
| **Total**    | test_size + 1     | **~450 registros**|

---

## Referências

### Modelos

- **Chronos**: [GitHub](https://github.com/amazon-science/chronos-forecasting) | [Paper](https://arxiv.org/abs/2403.07815)
- **Lag-Llama**: [GitHub](https://github.com/time-series-foundation-models/lag-llama) | [Paper](https://arxiv.org/abs/2310.08278)
- **HuggingFace**: [Time Series Foundation Models](https://huggingface.co/time-series-foundation-models)

### Frameworks

- **daltoolbox**: [GitHub](https://github.com/cefet-rj-dal/daltoolbox)
- **tspredit**: [GitHub](https://github.com/cefet-rj-dal/tspredit)
- **reticulate**: [Documentação](https://rstudio.github.io/reticulate/)

### Arquivos de Integração

- `chronos/src/integrations/ts_chronos.py` - Implementação Python Chronos
- `chronos/src/integrations/ts_chronos.R` - Interface R Chronos
- `llama/src/integrations/ts_lag_llama.py` - Implementação Python Lag-Llama
- `llama/src/integrations/ts_lag_llama.R` - Interface R Lag-Llama
- `datasets/{dataset}/experiment.R` - Framework de experimentos
- `datasets/{dataset}/wf_arima.R` - Script ARIMA específico

---

## Conclusão

Este sistema implementa uma **pipeline completa** de experimentos de séries temporais que:

1. ✅ **Integra** Python (LLMs) com R (frameworks estatísticos)
2. ✅ **Utiliza** daltoolbox e tspredit para experimentos padronizados
3. ✅ **Executa** 225 séries × 3 modelos = 675 experimentos
4. ✅ **Gera** resultados em formato .rdata (R), CSV e JSON
5. ✅ **Permite** análise fácil em R, Python ou ferramentas de BI
6. ✅ **Garante** reprodutibilidade via Docker

**Tempo total:** ~1-2 horas para executar todos os experimentos pela primeira vez.

**Requisitos de sistema:**
- Python 3.8+ (recomendado 3.12)
- R 4.0+ (recomendado 4.5)
- 8 GB RAM (mínimo), 16 GB recomendado
- 10 GB espaço em disco
- Opcional: GPU CUDA para acelerar modelos LLM


