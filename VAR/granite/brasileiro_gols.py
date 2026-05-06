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
BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
DATA_PATH: Path = BASE_DIR / "Brasileirao_Dataset" / "campeonato-brasileiro-gols.csv"

# --- CONFIGURAÇÃO DE DADOS ---
# Carregamos e garantimos que a coluna de rodada tenha o nome correto
full_df: pd.DataFrame = pd.read_csv(DATA_PATH)
if 'rodata' in full_df.columns:
    full_df.rename(columns={'rodata': 'rodada'}, inplace=True)

# Instância do LLM (Llama 3 via Ollama)
llm: OllamaLLM = OllamaLLM(model="granite4.1:8b", temperature=0)

# --- SCHEMA ---
# Schema focado no arquivo de gols
FULL_COLUMN_DESCRIPTION: str = """
- partida_id: Unique identifier for the match.
- rodada: Round number of the championship.
- clube: Name of the club that scored the goal.
- atleta: Name of the athlete who scored the goal.
- minuto: Minute of the match when the goal was scored (string or int).
- tipo_de_gol: Type of goal scored (e.g., 'Gol Contra', 'Penalty'). If the value is NaN or empty, it is a regular goal.
"""

# --- ETAPA 1: O ARQUITETO (Tradução + Lógica) ---
def architect_instruction(user_query: str) -> str:
    """
    Traduz o pedido do usuário e gera uma especificação técnica focada em análise de gols e artilharia.
    """
    print(f"[*] Gerando especificação técnica de gols...")
    template: str = """
    You are a Senior Data Architect specializing in sports statistics. 
    Your goal is to translate the user's request (if not in English) and create a precise technical specification for a Data Analyst to analyze goal data.

    STRICT RULES:
    1. DO NOT use backticks (`) or markdown code blocks.
    2. Use ONLY plain English text for the analysis logic.
    3. GOAL ANALYSIS LOGIC:
       - To find TOP SCORERS: Instruct to group by 'atleta' and count the number of rows.
       - To analyze CLUB PERFORMANCE: Group by 'clube' and count the goals.
       - To filter by TYPE: Use the 'tipo_de_gol' column. Note that regular goals might have NaN values.
       - ALWAYS specify which columns to use for grouping and counting.

    FULL SCHEMA:
    {schema}

    USER REQUEST: {query}

    TASK:
    1. Translate and refine the user request into a clear English question.
    2. Select strictly necessary columns from the Schema.
    3. Define step-by-step logical instructions (filters, aggregations).

    OUTPUT FORMAT:
    REQUEST: [The refined request in English]
    REQUIRED COLUMNS: [List names and descriptions]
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
3. NO CHAT: Output ONLY the Final Answer after the observation.
4. VARIABLE ASSIGNMENT: Assign filtered/grouped data to variables (e.g., goals_per_player) to use them in the next steps.

Format:
Thought: [reasoning]
Action: python_repl_ast
Action Input: [Python code with print()]
Observation: [Result]
Final Answer: [The result based on the observation]
"""

# Inicializa o agente de pandas focado no DataFrame de gols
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
    Loop principal de interação focado em artilharia e gols do Brasileirão.
    """
    print("="*50)
    print("SCOUT BRASILEIRÃO - ANALISTA DE GOLS (GRANITE)")
    print("Ex: 'Quem fez mais gols?' ou 'Quantos gols de pênalti o Flamengo fez?'")
    print("="*50)

    while True:
        try:
            user_query: str = input("\n> Pergunta sobre gols: ")
            if user_query.lower() in ['sair', 'exit', 'quit']: break
            if not user_query.strip(): continue

            technical_spec: str = architect_instruction(user_query)
            print(f"\n[Especificação Técnica]:\n{technical_spec}\n")
            
            response: Dict[str, Any] = agent.invoke({"input": technical_spec})
            print(f"\nRESPOSTA FINAL:\n{response['output']}\n" + "="*20)

        except Exception as e:
            print(f"\nErro: {e}")

if __name__ == "__main__":
    run_scout()
