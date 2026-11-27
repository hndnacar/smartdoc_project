from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import shutil
from werkzeug.utils import secure_filename

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

app = Flask(__name__)
CORS(app)

# 1. KLASÖR AYARLARI
UPLOAD_FOLDER = 'docs'
FAISS_INDEX_FOLDER = 'faiss_index'

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

print("Sistem ayağa kalkıyor, yerel hafıza ve Llama 3.2 yükleniyor...")

# 2. HAFIZA (FAISS) YÜKLEME VEYA SIFIRDAN OLUŞTURMA
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

def load_or_create_vector_store():
    if os.path.exists(FAISS_INDEX_FOLDER):
        return FAISS.load_local(FAISS_INDEX_FOLDER, embeddings, allow_dangerous_deserialization=True)
    else:
        # Eğer hafıza klasörü yoksa (veya silinmişse) boş bir hafıza başlatıyoruz
        dummy_db = FAISS.from_texts(["Sistem başlatıldı, henüz döküman yüklenmedi."], embeddings)
        dummy_db.save_local(FAISS_INDEX_FOLDER)
        return dummy_db

vector_store = load_or_create_vector_store()
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

llm = ChatOllama(model="mistral", temperature=0.0)

system_prompt = (
    "Sen Martur Fompak için geliştirilmiş bir yapay zeka asistanısın. "
    "Aşağıdaki bağlamı (context) kullanarak kullanıcının sorusuna anlaşılır bir şekilde Türkçe cevap ver. "
    "Eğer sorunun cevabı aşağıdaki bağlamda yoksa 'Bu konu hakkında dökümanlarda bilgi bulamadım' de, kesinlikle bilgi uydurma.\n\n"
    "Bağlam: {context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def build_chain():
    global rag_chain
    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

build_chain()

# --- MEVCUT ROTALAR ---

@app.route('/ask', methods=['POST'])
def ask_question():
    data = request.get_json()
    user_question = data.get("question", "")
    if not user_question:
        return jsonify({"error": "Soru boş olamaz"}), 400
    try:
        answer = rag_chain.invoke(user_question)
        source_docs = retriever.invoke(user_question)
        return jsonify({
            "answer": answer.strip(),
            "sources": [doc.page_content for doc in source_docs]
        }), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/upload', methods=['POST'])
def upload_file():
    global vector_store, retriever
    if 'file' not in request.files:
        return jsonify({"error": "İstek içinde dosya bulunamadı."}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Herhangi bir dosya seçilmedi."}), 400
        
    if file and file.filename.endswith('.pdf'):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            loader = PyPDFLoader(filepath)
            documents = loader.load()
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            texts = text_splitter.split_documents(documents)
            
            vector_store.add_documents(texts)
            vector_store.save_local(FAISS_INDEX_FOLDER)
            
            retriever = vector_store.as_retriever(search_kwargs={"k": 3})
            build_chain() 
            
            return jsonify({"message": f"'{filename}' başarıyla yüklendi!"}), 200
        except Exception as e:
            return jsonify({"error": f"Dosya işlenirken hata oluştu: {str(e)}"}), 500
    else:
        return jsonify({"error": "Sadece PDF dosyaları desteklenmektedir."}), 400

# --- YENİ EKLENEN ROTALAR (FRONTEND İÇİN) ---

@app.route('/list_docs', methods=['GET'])
def list_docs():
    """Yüklenen dökümanların listesini Frontend'e gönderir"""
    try:
        if not os.path.exists(UPLOAD_FOLDER):
            return jsonify({"files": []}), 200
            
        files = os.listdir(UPLOAD_FOLDER)
        pdf_files = [f for f in files if f.endswith('.pdf')]
        return jsonify({"files": pdf_files}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/clear_memory', methods=['POST'])
def clear_memory():
    """Tehlikeli İşlem: Tüm veritabanını ve PDF'leri siler"""
    global vector_store, retriever
    try:
        # 1. PDF dosyalarını sil
        if os.path.exists(UPLOAD_FOLDER):
            for filename in os.listdir(UPLOAD_FOLDER):
                file_path = os.path.join(UPLOAD_FOLDER, filename)
                if os.path.isfile(file_path):
                    os.unlink(file_path)
                    
        # 2. FAISS veritabanını (hafızayı) tamamen sil
        if os.path.exists(FAISS_INDEX_FOLDER):
            shutil.rmtree(FAISS_INDEX_FOLDER)
            
        # 3. Tertemiz, boş bir hafıza oluştur
        vector_store = load_or_create_vector_store()
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})
        build_chain()
        
        return jsonify({"message": "Yapay zeka hafızası ve tüm dosyalar başarıyla sıfırlandı!"}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=False, port=5000)