from ctransformers.langchain import CTransformers
from langchain.chains.llm import LLMChain
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings


CAMINHO_DB = "db"
NOME_MODELO_EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
CAMINHO_LLM = "Phi-3-mini-4k-instruct-q4.gguf"

prompt_template = """
Responda a pergunta do usuario:
{pergunta}

com base nessas iformações:

{base_conhecimento}

Se você não encontrar a resposta para a pergunta do usuario nessas informações,
responda não sei te dizer isso """

pergunta = input("Escreva sua pergunta: ")

funcao_embeddings = HuggingFaceEmbeddings(
    model_name = NOME_MODELO_EMBEDDING,
)
db = Chroma(persist_directory=CAMINHO_DB, embedding_function=funcao_embeddings)

llm = CTransformers (
    model = CAMINHO_LLM,
    model_type= 'phi3',
    max_new_tokens=1024,
    temperature=0.7
)

prompt = PromptTemplate(template=prompt_template, input_variables=['pergunta', 'base_conhecimento'])
llm_chain = LLMChain(prompt=prompt, llm=llm)

resultados = db.similarity_search_with_relevance_scores(pergunta, k= 3)

# 7. Filtrar resultados e criar a base de conhecimento
# Apenas usamos documentos com score de relevância > 0.7
documentos_relevantes = [doc.page_content for doc, score in resultados if score > 0.7]
base_conhecimento = "\n\n---\n\n".join(documentos_relevantes)

# 8. Executar a chain para obter a resposta
if base_conhecimento: # Se encontrámos documentos relevantes
    print("\nGerando resposta...\n")
    resposta = llm_chain.invoke({'pergunta': pergunta, 'base_conhecimento': base_conhecimento})
    print("Resposta:", resposta['text'])
else:
    print("Não encontrei informações relevantes no documento para responder a essa pergunta.")