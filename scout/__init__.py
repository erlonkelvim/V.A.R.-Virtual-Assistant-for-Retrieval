from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_ollama import OllamaLLM
import pandas as pd

# 1. Carregando e limpando o dataset
full_df = pd.read_csv('/Users/erlon/Scout/Brasileirao_Dataset/campeonato-brasileiro-full.csv')
full_df['data'] = pd.to_datetime(full_df['data'], dayfirst=True)

# Reduzindo colunas para evitar confusão do modelo
df = full_df.copy()

# 2. Configurar o LLM (temperatura 0 é essencial para consistência)
llm = OllamaLLM(model="llama3", temperature=0)

# 3. Prompt extremamente restrito para forçar o uso da ferramenta
prefix = """
Você é um analista de dados especializado em Python e Pandas.
VOCÊ DEVE USAR A FERRAMENTA 'python_repl_ast' PARA REALIZAR QUALQUER ANÁLISE.

Colunas do DataFrame 'df':
- ID: Identificador único numérico da partida.
- rodada: Número da rodada em que a partida foi realizada.
- data: Objeto datetime representando a data da partida. Use df['data'].dt.year para filtrar o ano.
- hora: Horário de início da partida (formato HH:MM).
- mandante: String com o nome do clube mandante da partida.
- visitante: String com o nome do time visitante.
- formacao_mandante: Esquema tático (formação) utilizado pelo time mandante (ex: 4-4-2).
- formacao_visitante: Esquema tático (formação) utilizado pelo time visitante (ex: 4-4-2).
- tecnico_mandante: Nome do técnico responsável pela equipe mandante.
- tecnico_visitante: Nome do técnico responsável pela equipe visitante.
- vencedor: String com o nome do time que venceu. Quando houver empate, o valor será "-".
- arena: Nome do estádio ou arena onde ocorreu a partida.
- mandante_Placar: Número de gols marcados pelo clube mandante.
- visitante_Placar: Número de gols marcados pelo clube visitante.
- mandante_Estado: Sigla do Estado (UF) do clube mandante.
- visitante_Estado: Sigla do Estado (UF) do clube visitante.

FORMATO OBRIGATÓRIO DE RESPOSTA:
Thought: [Seu raciocínio aqui]
Action: python_repl_ast
Action Input: [O código Python para executar, ex: df.head()]
Observation: [O resultado será mostrado aqui]
... (Repita se necessário)
Thought: Eu sei a resposta final.
Final Answer: [Sua resposta final aqui]

NÃO dê explicações ou conversas fora desse formato.
"""

# 4. Criar o agente com configurações de execução corrigidas
agent = create_pandas_dataframe_agent(
    llm, 
    df, 
    verbose=True, 
    allow_dangerous_code=True,
    agent_executor_kwargs={"handle_parsing_errors": True},
    prefix=prefix
)

# 5. Execução
try:
    # Pergunta direta e técnica
    question = "entre 2010 e 2019, qual time teve o maior número de vitórias como visitante? Filtre os jogos onde o nome na 'vencedor' seja igual ao nome na coluna 'visitante' entre os anos de 2010 e 2019 e conte as ocorrências."
    response = agent.invoke({"input": question})
    print("\n--- RESPOSTA FINAL ---")
    print(response["output"])
except Exception as e:
    print(f"\nErro na execução: {e}")
