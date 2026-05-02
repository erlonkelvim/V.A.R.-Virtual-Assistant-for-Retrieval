from pathlib import Path
from typing import Any, Dict

import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

# --- CONFIGURAÇÃO DE CAMINHOS ---
# Define o caminho base do projeto de forma dinâmica
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = BASE_DIR / "Brasileirao_Dataset" / "campeonato-brasileiro-full.csv"

# --- CONFIGURAÇÃO DE DADOS ---
# Carregando o dataset completo do Brasileirão
# Utilizamos tipagem explícita conforme manual da Proffer
full_df: pd.DataFrame = pd.read_csv(DATA_PATH)
full_df['data'] = pd.to_datetime(full_df['data'], dayfirst=True)

# Instância do LLM (Llama 3 via Ollama)
llm: OllamaLLM = OllamaLLM(model="llama3", temperature=0)

# --- SCHEMA ---
FULL_COLUMN_DESCRIPTION = """
- ID: Unique numerical identifier for the match.
- rodada: Round number in which the match was played.
- data: Datetime object representing the match date. Use df['data'].dt.year to filter by year. MANDATORY for any time-based query.
- hora: Match start time (format HH:MM).
- mandante: String, Name of the Home Team.
- visitante: String, Name of the Away Team.
- formacao_mandante: Tactical formation used by the home team (e.g., 4-4-2).
- formacao_visitante: Tactical formation used by the away team (e.g., 4-4-2).
- tecnico_mandante: Name of the home team's coach.
- tecnico_visitante: Name of the away team's coach.
- vencedor: String, Name of the Winning Team. 
    * If vencedor == visitante, the Away Team won.
    * If vencedor == mandante, the Home Team won.
    * If vencedor == "-", it was a Draw.
- arena: Name of the stadium or arena where the match took place.
- mandante_Placar: Integer, number of goals scored by the home team.
- visitante_Placar: Integer, number of goals scored by the away team.
- mandante_Estado: State (UF) abbreviation of the home team.
- visitante_Estado: State (UF) abbreviation of the away team.
"""

# --- ETAPA 1: O TRADUTOR (L1) ---
def translate_query(user_input: str) -> str:
    """
    Traduz a pergunta do usuário para inglês simples para melhorar a compreensão do LLM.
    """
    print(f"[*] L1: Traduzindo pergunta...")
    template: str = "Translate the following request to plain English. Output ONLY the translation: {text}"
    prompt: PromptTemplate = PromptTemplate.from_template(template)
    chain = prompt | llm
    result: Any = chain.invoke({"text": user_input})
    return str(result).strip()

# --- ETAPA 2: O ARQUITETO / REFINADOR (L2) ---
def architect_instruction(english_query: str) -> str:
    """
    Gera uma especificação técnica detalhada baseada no schema para o agente executor.
    """
    print(f"[*] L2: Gerando lógica técnica (Texto puro)...")
    template: str = """
    You are a Senior Data Architect. Use the provided Schema to create a technical specification for a Data Analyst.

    STRICT RULES:
    1. DO NOT use backticks (`) or markdown code blocks.
    2. DO NOT write actual Python code snippets.
    3. Use ONLY plain English text to describe the logic.
    4. Define precisely how to identify an away win (vencedor equals visitante).

    FULL SCHEMA:
    {schema}

    USER REQUEST: {query}

    TASK:
    1. Select ONLY the columns from the Schema that are strictly necessary to answer the request.
    2. Provide the Name and Description for each selected column.
    3. Define the precise logical steps (filters, aggregations).
    4. Explicitly state that 'vencedor' is the NAME of the team (string comparison).

    OUTPUT FORMAT:
    REQUEST: [the improoved version of the user request as a question the agent need to answer]
    REQUIRED COLUMNS: [List names and descriptions here]
    ANALYSIS LOGIC: [Step-by-step instruction in English]
    """
    prompt: PromptTemplate = PromptTemplate.from_template(template)
    chain = prompt | llm
    result: Any = chain.invoke({"schema": FULL_COLUMN_DESCRIPTION, "query": english_query})
    return str(result).strip()

# --- ETAPA 3: O AGENTE EXECUTOR (L3) ---
agent_prefix: str = """
You are a Robotic Data Analyst. Solve the TECHNICAL SPECIFICATION using 'python_repl_ast'.
YOU MUST ALWAYS use print() to see your results.

CRITICAL RULES:
1. TERMINATION: As soon as you find the answer in an 'Observation', you MUST provide the 'Final Answer' and STOP.
2. NO REPETITION: Do not repeat thoughts or actions once you have the data.
3. NO CHAT: Do not provide explanations, summaries, or conversational filler. Output ONLY the Final Answer after the observation.
4. VARIABLE ASSIGNMENT: Assign filtered data to variables (e.g., filtered_df) to use them in the next steps.

Format:
Thought: [reasoning]
Action: python_repl_ast
Action Input: [Python code with print()]
Observation: [Result]
Final Answer: [The result based on the observation]
"""

# Inicializa o agente de pandas
# allow_dangerous_code é necessário para execução de código local
agent: Any = create_pandas_dataframe_agent(
    llm, 
    full_df, 
    verbose=True, 
    allow_dangerous_code=True,
    agent_executor_kwargs={"handle_parsing_errors": True},
    prefix=agent_prefix
)

def run_scout() -> None:
    """
    Loop principal de interação com o usuário para análise de dados do Brasileirão.
    """
    print("="*50)
    print("SCOUT BRASILEIRÃO - ANALISTA IA")
    print("Digite sua pergunta sobre o campeonato ou 'sair' para encerrar.")
    print("="*50)

    while True:
        try:
            user_query: str = input("\n> Pergunta: ")
            
            if user_query.lower() in ['sair', 'exit', 'quit']:
                print("Encerrando Scout. Até logo!")
                break
            
            if not user_query.strip():
                continue

            # 1. Tradução (L1)
            english_query: str = translate_query(user_query)
            
            # 2. Arquitetura e Seleção de Contexto (L2)
            technical_spec: str = architect_instruction(english_query)
            print(f"\n[Especificação Técnica (L2)]:\n{technical_spec}\n")
            
            # 3. Execução (L3)
            response: Dict[str, Any] = agent.invoke({"input": technical_spec})
            
            print("\n" + "="*20)
            print("RESPOSTA FINAL:")
            print(response["output"])
            print("="*20)

        except KeyboardInterrupt:
            print("\nEncerrando...")
            break
        except Exception as e:
            print(f"\nErro na execução: {e}")

if __name__ == "__main__":
    run_scout()
