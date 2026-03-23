
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

print("Loading documents...")

embeddings=HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

loader=DirectoryLoader('docs/',glob="./*.txt", loader_cls=TextLoader, loader_kwargs={'encoding':'utf-8'})
docs=loader.load()

text_splitter=RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks=text_splitter.split_documents(docs)

db=FAISS.from_documents(chunks, embeddings)
db.save_local("faiss_index")



print("TXT files indexed successfully")
