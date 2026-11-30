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

from feedback.db import init_db, normalize_rating, save_feedback, update_feedback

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
PLACEHOLDER_TEXT = "Sistem başlatıldı, henüz döküman yüklenmedi."

def remove_placeholder_docs(vs):
    """Gerçek dökümanlar mevcutsa başlangıçtaki boş yer tutucu kaydı FAISS'ten temizler."""
    doc_dict = getattr(vs.docstore, "_dict", {})
    placeholder_ids = [
        doc_id for doc_id, doc in doc_dict.items()
        if doc.metadata.get("__placeholder__") or doc.page_content.strip() == PLACEHOLDER_TEXT
    ]
    real_doc_count = len(doc_dict) - len(placeholder_ids)
    if placeholder_ids and real_doc_count > 0:
        vs.delete(placeholder_ids)
        vs.save_local(FAISS_INDEX_FOLDER)

def load_or_create_vector_store():
    if os.path.exists(FAISS_INDEX_FOLDER):
        vs = FAISS.load_local(FAISS_INDEX_FOLDER, embeddings, allow_dangerous_deserialization=True)
        remove_placeholder_docs(vs)
        return vs
    else:
        # Eğer hafıza klasörü yoksa (veya silinmişse) boş bir hafıza başlatıyoruz
        dummy_db = FAISS.from_texts(
            [PLACEHOLDER_TEXT],
            embeddings,
            metadatas=[{"__placeholder__": True}],
        )
        dummy_db.save_local(FAISS_INDEX_FOLDER)
        return dummy_db

vector_store = load_or_create_vector_store()
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

MODEL_NAME = os.environ.get("OLLAMA_MODEL", "mistral")
llm = ChatOllama(model=MODEL_NAME, temperature=0.0)
init_db()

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
            "sources": [doc.page_content for doc in source_docs],
            "model": MODEL_NAME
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
            remove_placeholder_docs(vector_store)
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


# --- KULLANICI GERİ BİLDİRİMİ ROTALARI ---

@app.route('/feedback', methods=['POST'])
def submit_feedback():
    """Kullanıcı geri bildirimini yerel SQLite veritabanına (feedback/feedback.db) kaydeder."""
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    answer = (data.get("answer") or "").strip()
    sources = data.get("sources") if isinstance(data.get("sources"), list) else []
    model_name = (data.get("model_name") or data.get("model") or MODEL_NAME).strip()
    rating = normalize_rating(data.get("rating"))
    comment = (data.get("comment") or "").strip()

    if not question or not answer:
        return jsonify({"error": "Soru ve cevap alanları zorunludur."}), 400
    if rating is None:
        return jsonify({"error": "Geçerli bir değerlendirme ('up' veya 'down') gönderilmelidir."}), 400

    try:
        record = save_feedback(
            question=question,
            answer=answer,
            sources=sources,
            model_name=model_name,
            rating=rating,
            comment=comment,
        )
        return jsonify({
            "message": "Geri bildiriminiz kaydedildi.",
            **record,
        }), 201
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/feedback/<int:feedback_id>', methods=['PATCH'])
def edit_feedback(feedback_id):
    """Mevcut geri bildirim kaydının puanını veya isteğe bağlı yorumunu günceller."""
    data = request.get_json(silent=True) or {}
    rating = data.get("rating") if "rating" in data else None
    comment = data.get("comment") if "comment" in data else None

    if rating is None and comment is None:
        return jsonify({"error": "Güncellenecek alan (rating veya comment) belirtilmelidir."}), 400
    if rating is not None and normalize_rating(rating) is None:
        return jsonify({"error": "Geçersiz değerlendirme ('up' veya 'down')."}), 400

    try:
        updated = update_feedback(feedback_id=feedback_id, rating=rating, comment=comment)
        if not updated:
            return jsonify({"error": "Geri bildirim kaydı bulunamadı."}), 404
        return jsonify({"message": "Geri bildirim güncellendi.", "id": feedback_id}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=False, port=5000)