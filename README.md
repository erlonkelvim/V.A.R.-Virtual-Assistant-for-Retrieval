# V.A.R. — Virtual Assistant for Retrieval

O **V.A.R.** é um assistente inteligente especializado na análise e recuperação de dados históricos do Campeonato Brasileiro de Futebol (2003-2024). Ele utiliza uma arquitetura de Agentes de IA (Arquiteto + Executor) para traduzir perguntas em linguagem natural em consultas técnicas e execução de código Python/Pandas.

## 🚀 Como Funciona: Arquitetura G.O.L.

O maior desafio de usar IAs generativas em dados estruturados (CSV/SQL) é a **alucinação factual**: a IA muitas vezes tenta "adivinhar" o resultado estatístico em vez de calculá-lo. Para resolver isso, o projeto utiliza a arquitetura **G.O.L. (Generative Orchestrated Logic)**, que separa a interpretação da execução em três tempos:

1.  **G**eração da Intenção (O Arquiteto): Recebe sua pergunta do usuário, analisa o esquema dos dados e gera uma especificação técnica detalhada.
2.  **O**rquestração da Execução (O Executor): Um analista robótico que traduz a especificação em código Python/Pandas real.
3.  **L**ógica de Recuperação: O código é executado diretamente sobre o CSV, garantindo que a resposta final seja **calculada** matematicamente, e não "prevista" pelo modelo de linguagem.

## 📋 Pré-requisitos

Antes de começar, você precisará de:
*   **Python 3.12+** (Recomendamos o uso do [uv](https://github.com/astral-sh/uv) para gerenciamento de pacotes).
*   **Ollama:** Para rodar os modelos de linguagem localmente.
*   **Google AI Studio Key (Opcional):** Caso deseje utilizar o motor Gemini.

## 🛠️ Instalação e Configuração

### 1. Clonar o Repositório e Instalar Dependências
Utilizando o `uv`, a instalação é instantânea e isolada:
```bash
uv sync
```

### 2. Configurar o Ollama e Modelos Locais
O **V.A.R.** suporta múltiplos modelos, mas a performance varia consideravelmente:

1.  Baixe e instale o [Ollama](https://ollama.com/).
2.  No terminal, baixe os modelos desejados:
    *   **Recomendado:** `ollama run granite4.1:8b` (O melhor equilíbrio entre velocidade e precisão local).
    *   `ollama run llama3.1` (Tende a cometer mais erros de lógica de dados).
    *   `ollama run qwen3.5:9b` (Respostas precisas, porém muito lento em hardware comum).

### 3. Configurar Variáveis de Ambiente
Crie um arquivo `.env` na raiz do projeto:
```env
# Necessário apenas se for usar o llm_gemini.py
GOOGLE_API_KEY=sua_chave_aqui
```

## 🏃 Como Executar

O projeto oferece diferentes "motores" dependendo do modelo que você deseja usar. Os scripts estão localizados na pasta `VAR/`.

### 🥇 Recomendação Local (Granite)
Para a melhor experiência rodando 100% offline, utilize o motor Granite:
```bash
python VAR/llm_granite.py
```

### ☁️ Opção em Nuvem (Gemini)
Se você possui uma chave de API, o Gemini é o mais rápido de todos, porém possui limites de uso gratuito:
```bash
python VAR/llm_gemini.py
```

### 🧪 Outros Motores
*   **Llama:** `python VAR/llm_llama.py`
*   **Qwen:** `python VAR/llm_qwen.py`

## 📊 Datasets Disponíveis
O assistente tem acesso aos seguintes dados na pasta `Brasileirao_Dataset/`:
*   `campeonato-brasileiro-full.csv`: Dados completos de partidas, placares, técnicos e formações.

## 💡 Dicas de Uso
*   Seja específico nas datas: "Entre 2010 e 2019, qual time teve o maior número de vitórias como visitante?"
*   O modelo **Granite** é o "braço direito" deste projeto por ser resiliente e seguir rigorosamente as instruções de filtragem de dados.

## Créditos e Agradecimentos

Este projeto utiliza o conjunto de dados do [Brasileirao_Dataset](https://github.com/adaoduque/Brasileirao_Dataset), mantido por [@adaoduque](https://github.com/adaoduque). 
Agradeço imensamente pelo esforço em organizar e disponibilizar esses dados para a comunidade.
