#load all the data text files  +convert to embedding vector+ store in chromadb
from pathlib import Path
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain.embeddings import init_embeddings
import chromadb

load_dotenv()
folder_path=Path(r"C:\Users\HP\OneDrive\Desktop\sunbeam\SunbeamChatBot\data")
text_files=list(folder_path.rglob("*.txt"))
all_docs=[]
for file_path in text_files:
    loader=TextLoader(str(file_path),encoding="utf-8")
    docs=loader.load()
    all_docs.extend(docs)

    print("Loaded: ",file_path.name)

# Separate
text_data=[doc.page_content for doc in all_docs ]
text_info=[doc.metadata for doc in all_docs]
text_ids=[text_path.stem for text_path in text_files]

#Creating embedding model
emb_model= init_embeddings(
    model="google_genai:gemini-embedding-2",
    api_key=os.getenv("GEMINI_API_KEY")
)
#creating Vectors for embedding model
emb_vector=emb_model.embed_documents(text_data)

#Create cromadb datbase and store all vectors in it. 
try:
    VECDB_PATH="./knowledge_base"
    db=chromadb.PersistentClient(VECDB_PATH)
    VECDB_COLLECTION="Sunbeam_Internship_prog"
    collection =db.get_or_create_collection(VECDB_COLLECTION)
    collection.add(ids=text_ids,embeddings=emb_vector,metadatas=text_info,documents=text_data)
    print(f"Sunbeam Internship service conent is saved in database :{len(text_data)}")

except Exception as e:
    print("ERROR: ",e)
