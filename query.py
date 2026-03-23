from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


print("Loading local embeddings and index...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

print("Loading Faiss...")
db=FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
retriever=db.as_retriever(search_kwargs={"k":5})

llm=OllamaLLM(model="llama3.2:3b",temperature=0.2)

template="""
You are a helpful and honest AI assistant. Use ONLY the provided context to answer the user's question. 
If the question is out of context, say: "I don't have any information about this."
Do not use any outside knowledge and guess.
Answer in the same language the user ask.

Context:{context}

Question:{question}

Answer:
"""
prompt=ChatPromptTemplate.from_template(template)

rag_chain=(
    {"context":retriever,"question":RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

print("\nRAG System Ready...")

while True:
    user_input = input("\nAsk a question (type 'exit' to quit): ")
    if user_input.lower() == "exit":
        break

    try:
        print("Thinking...")
        response=rag_chain.invoke(user_input)
        print("\nAnswer:", response)
    except Exception as e:
        print(f"\nError: {e}")
       