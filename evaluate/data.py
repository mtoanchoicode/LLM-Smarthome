from langchain.vectorstores import Chroma
from langchain.embeddings import OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(chunk_size=250)

docs = text_splitter.split_documents(base_docs)

vectorstore = Chroma.from_documents(docs, OpenAIEmbeddings())

#len(docs)

print(max([len(chunk.page_content) for chunk in docs]))

base_retriever = vectorstore.as_retriever(search_kwargs={"k" : 2})

relevant_docs = base_retriever.get_relevant_documents("What is Retrieval Augmented Generation?")

#len(relevant_docs)