from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
import pandas as pd

# --- CONFIGURAÇÃO DE DADOS ---
# Carregando o dataset completo do Brasileirão
full_df = pd.read_csv('/Users/erlon/Scout/Brasileirao_Dataset/campeonato-brasileiro-full.csv')
full_df['data'] = pd.to_datetime(full_df['data'], dayfirst=True)

# Instância do LLM (Llama 3 via Ollama)
llm = OllamaLLM(model="llama3", temperature=0)

# --- CONTEXTO COMPLETO DAS COLUNAS EM INGLÊS ---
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

# --- ETAPA 1: O REFINADOR ---
def refine_query(user_question):
    print(f"[*] Refinando pergunta: '{user_question}'...")
    
    template = """
    You are a Senior Data Architect. Your goal is to generate a PERFECT technical specification for a Pandas Analyst.

    DATABASE SCHEMA:
    {all_columns}

    USER REQUEST: {question}

    YOUR TASK:
    1. LIST precisely which columns from the schema are needed.
    2. DESCRIBE the logical filter for the requested years using the 'data' column.
    3. EXPLAIN the calculation: how to identify the specific condition (e.g., Away Wins by checking if 'vencedor' == 'visitante').
    4. COMMAND the analyst to group by team and find the result.

    STRICT RULES:
    - Language: English.
    - NO code blocks.
    - NO conversational filler.
    - BE EXPLICIT: 'vencedor' contains the NAME of the team, not a boolean.

    OUTPUT FORMAT:
    COLUMNS TO USE: [list here]
    ANALYSIS STEPS: [step-by-step description here]
    
    REFINED SPECIFICATION:"""

    prompt_template = PromptTemplate.from_template(template)
    chain = prompt_template | llm
    
    refined = chain.invoke({"all_columns": FULL_COLUMN_DESCRIPTION, "question": user_question})
    return refined.split("REFINED SPECIFICATION:")[-1].strip()

# --- ETAPA 2: O AGENTE EXECUTOR ---
agent_prefix = """
You are a high-precision Data Analyst. 
Solve the technical specification using 'python_repl_ast' on the DataFrame 'df'.

RULES:
1. Always check the column names in 'df' before processing.
2. Use variables to store intermediate results (e.g., filtered_df).
3. Your Final Answer must be based STRICTLY on the code output.

Format:
Thought: [reasoning]
Action: python_repl_ast
Action Input: [code]
Observation: [result]
...
Final Answer: [result]
"""

agent = create_pandas_dataframe_agent(
    llm, 
    full_df, 
    verbose=True, 
    allow_dangerous_code=True,
    agent_executor_kwargs={"handle_parsing_errors": True},
    prefix=agent_prefix
)

# --- FLUXO DE EXECUÇÃO ---
try:
    user_input = "entre 2010 e 2019, qual time teve o maior número de vitórias como visitante?"
    
    # 1. Refinamento (Prompt Engineer)
    instruction = refine_query(user_input)
    print(f"\n[Instrução Técnica]:\n{instruction}\n")
    
    # 2. Executar o Agente
    response = agent.invoke({"input": instruction})
    
    print("\n--- RESPOSTA FINAL ---")
    print(response["output"])

except Exception as e:
    print(f"\nErro na execução: {e}")
