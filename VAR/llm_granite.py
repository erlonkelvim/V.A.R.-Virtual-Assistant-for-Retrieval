import readline
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
 
# Configuração de histórico para o readline
histfile = Path.home() / ".scout_history"
try:
    readline.read_history_file(histfile)
    # Define o número máximo de itens no histórico
    readline.set_history_length(1000)
except FileNotFoundError:
    pass

import atexit
atexit.register(readline.write_history_file, histfile)

# --- CONFIGURAÇÃO DE CAMINHOS ---
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = BASE_DIR / "Brasileirao_Dataset" / "campeonato-brasileiro-full.csv"

# --- CONFIGURAÇÃO DE DADOS ---
# Carregamos e garantimos que a coluna de rodada tenha o nome correto
full_df: pd.DataFrame = pd.read_csv(DATA_PATH)
if 'rodata' in full_df.columns:
    full_df.rename(columns={'rodata': 'rodada'}, inplace=True)
full_df['data'] = pd.to_datetime(full_df['data'], dayfirst=True)

# Instância do LLM (Llama 3 via Ollama)
llm: OllamaLLM = OllamaLLM(model="granite4.1:8b", temperature=0)

# --- SCHEMA ---
# Tornamos a explicação de 'vencedor' mais versátil e clara
FULL_COLUMN_DESCRIPTION: str = """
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
- vencedor: String, name of the winning team (contains the team name or '-' for a draw).
    * TO FIND AWAY WINS ONLY: Filter matches where 'vencedor' column matches the 'visitante' column (df['vencedor'] == df['visitante']).
    * TO FIND HOME WINS ONLY: Filter matches where 'vencedor' column matches the 'mandante' column (df['vencedor'] == df['mandante']).
    * FOR TOTAL WIN COUNTS/ANALYSIS: You can use the 'vencedor' column directly (it already contains the team names). Just filter out '-' (draws) before counting or grouping.
- arena: Name of the stadium or arena where the match took place.
- mandante_Placar: Integer, number of goals scored by the home team.
- visitante_Placar: Integer, number of goals scored by the away team.
- mandante_Estado: State (UF) abbreviation of the home team.
- visitante_Estado: State (UF) abbreviation of the away team.
"""

# --- ETAPA 1: O ARQUITETO (Tradução + Lógica) ---
def architect_instruction(user_query: str) -> str:
    """
    Traduz o pedido do usuário (se necessário) e gera uma especificação técnica detalhada.
    """
    print(f"[*] Gerando especificação técnica...")
    template: str = """
    You are a Senior Data Architect. Your goal is to translate the user's request (if not in English) and create a precise technical specification for a Data Analyst.

    STRICT RULES:
    1. DO NOT use backticks (`) or markdown code blocks.
    2. Use ONLY plain English text for the analysis logic.
    3. WINNER IDENTIFICATION LOGIC:
       - To count specific AWAY WINS: Instruct the analyst to compare the 'vencedor' column with the 'visitante' column (df['vencedor'] == df['visitante']).
       - To count specific HOME WINS: Instruct the analyst to compare the 'vencedor' column with the 'mandante' column (df['vencedor'] == df['mandante']).
       - To analyze GENERAL wins: Use the 'vencedor' column directly as it contains team names, but filter out '-' (draws) first.
       - NEVER compare 'vencedor' with literal strings like 'visitante' or 'mandante'.

    FULL SCHEMA:
    {schema}

    USER REQUEST: {query}

    TASK:
    1. Translate and refine the user request into a clear English question.
    2. Select strictly necessary columns.
    3. Define step-by-step logical instructions (filters, aggregations).

    OUTPUT FORMAT:
    REQUEST: [The refined request in English]
    REQUIRED COLUMNS: [List names]
    ANALYSIS LOGIC: [Step-by-step instruction in English]
    """
    prompt: PromptTemplate = PromptTemplate.from_template(template)
    chain = prompt | llm
    result: Any = chain.invoke({"schema": FULL_COLUMN_DESCRIPTION, "query": user_query})
    return str(result).strip()

# --- ETAPA 3: O AGENTE EXECUTOR (L3) ---
agent_prefix: str = """
You are a Robotic Data Analyst. Solve the TECHNICAL SPECIFICATION using 'python_repl_ast'.
YOU MUST ALWAYS use print() to see your results.

PANDAS SYNTAX RULES:
1. ALWAYS use parentheses for multiple conditions in filters: df[(df['col1'] == val1) & (df['col2'] == val2)].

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
    print("V.A.R. — Virtual Assistant for Retrieval")
    print("Olá, eu sou o V.A.R., seu assistente de recuperação de dados do Brasileirão")
    print("Digite sua pergunta sobre o campeonato ou 'sair' para encerrar.")
    print("="*50)

    while True:
        try:
            user_query: str = input("\n> Pergunta: ")
            if user_query.lower() in ['sair', 'exit', 'quit']: break
            if not user_query.strip(): continue

            technical_spec: str = architect_instruction(user_query)
            print(f"\n[Especificação Técnica (L2)]:\n{technical_spec}\n")
            
            response: Dict[str, Any] = agent.invoke({"input": technical_spec})
            print(f"\nRESPOSTA FINAL:\n{response['output']}\n" + "="*20)

        except Exception as e:
            print(f"\nErro: {e}")

if __name__ == "__main__":
    run_scout()
