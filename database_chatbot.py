import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

### LOAD ###
def load_docs(source:str):
    if source.startswith("http"):
        return WebBaseLoader(source).load()
    return PyPDFLoader(source).load()

### CHUNK ###
def chunk_docs(docs):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(docs)

### EMBED + STORE ###
def build_vectorstore(chunks):
    return Chroma.from_documents(
        chunks, 
        OpenAIEmbeddings(model="text-embedding-3-small"),
        persist_directory="./chroma_db",
    )

### LOAD EXISTING ###
def load_vectorstore():
    return Chroma(embedding_function=OpenAIEmbeddings(model="text-embedding-3-small"),
                  persist_directory="./chroma_db",)


### BUILD CHAIN ###
def build_chain(vectorstore):
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    memory = ConversationBufferWindowMemory(k=5, memory_key="chat_history",output_key="answer", return_messages=True)
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k":4}),
        memory=memory,
        return_source_documents=True,
    )

### CHAT LOOP ###
def chat(chain):
    print("\n Database QnA ChatBot === Type ('quit' to exit)")
    while True:
        query = input("User: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        result = chain.invoke({"question":query})
        print(f"\nBot: {result['answer']}")
        sources = {d.metadata.get("source", "?") for d in result['source_documents']}
        print(f"[Sources: {', '.join(sources)}]\n")


if __name__=="__main__":
    import sys

    if len(sys.argv) > 1:
        # if a path to source is given -> ingest first 
        print(f"Ingesting: {sys.argv[1]}")
        docs = load_docs(sys.argv[1])
        chunks = chunk_docs(docs)
        vector_store = build_vectorstore(chunks)
        print(f" Done. {len(chunks)} chunks stored.")
    else:
        # load existing store and chat
        vector_store=load_vectorstore()

    chain = build_chain(vector_store)
    chat(chain)
