import os 
from dotenv import load_dotenv

#Document loader
from langchain_community.document_loaders import TextLoader , PyPDFLoader


#Text splitting
from langchain_classic.text_splitter import RecursiveCharacterTextSplitter

#Embedding and vector stores
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS 

from langchain_groq import ChatGroq

from langchain.chat_models import init_chat_model
from langchain_classic.prompts import PromptTemplate , ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

#Load API key
#os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")
#Config 

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 4

def load_documents_from_folder(folder_path: str):
    docs = []
    for filename in os.listdir(folder_path):
      file_path = os.path.join(folder_path, filename)
      if filename.endswith(".txt"):
          loader = TextLoader(file_path, encoding="utf-8")
          docs.extend(loader.load())
      elif filename.endswith(".pdf"):
          loader = PyPDFLoader(file_path)
          docs.extend(loader.load())
    return docs    
    

def chunk_documents(documents,chunk_size =  CHUNK_SIZE , chunk_overlap = CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP
    )    
    return splitter.split_documents(documents)


def create_vectorstore(documents):
   

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    return FAISS.from_documents(documents, embeddings)


prompt = ChatPromptTemplate.from_template("""
       You are a helpful AI assitant.
       Answer the question using only the provided context.
       if the answer is not present, say "I don't know" .
       
       Context: {context}
       question: {question}      
       
       Answer with citations.                           
                                         
""")



def rag_answer(query , vectorstore, k=4):
    retriever = vectorstore.as_retriever(search_type = "similarity" ,search_kwargs={"k":k})
    retrieved_docs= retriever.invoke(query)
    
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    sources = list(set(doc.metadata.get("source", "") for doc in retrieved_docs))
    
    llm = ChatGroq(model="openai/gpt-oss-120b",temperature=0)    
    chain = prompt | llm | StrOutputParser()
    
    answer = chain.invoke({
        "context": context,
        "question": query
    })
    
    return answer , sources


docs = load_documents_from_folder("docs")

print(f"Loaded {len(docs)} document pages")
print(docs)


DOCS_FOLDER = "docs"

print("Loading Documents ... ")
documents = load_documents_from_folder(DOCS_FOLDER)
print(f"Loaded {len(documents)} documents/pages")


print("CHUNKING DOCUMENTS..")
chunks = chunk_documents(documents)
print(f"Created {len(chunks)} chunks")

print("BUILDING VECTOR STORE..")
vectorstore = create_vectorstore(documents)

query = "How does the system reduce hallucinations?"
print(f"\nUser Question: {query}")

answer, sources = rag_answer(query, vectorstore)

print("\nAnswer:\n", answer)
print("\nSources:")
for src in sources:
        print("-", src)