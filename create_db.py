from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def create_vector_db():
    # 1. PDF'i Yükleme
    print("PDF yükleniyor...")
    # Buraya docs klasörüne koyduğun PDF'in tam adını yazmalısın
    loader = PyPDFLoader("docs/MarturFompak2.pdf") 
    documents = loader.load()

    # 2. Metni Parçalara Ayırma (Chunking)
    print("Metin parçalanıyor (Chunking)...")
    # Sayfaları 1000 karakterlik anlamlı bloklara bölüyoruz. 
    # overlap=200 değeri, cümlelerin ortadan kesilmemesi ve bağlamın kopmaması için parçaların birbiriyle kesişmesini sağlar.
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200
    )
    texts = text_splitter.split_documents(documents)
    print(f"Toplam {len(texts)} adet parça (chunk) oluşturuldu.")

    # 3. Embedding Modeli Yükleme (Hugging Face)
    print("Hugging Face Embedding modeli yükleniyor...")
    # Türkçe dökümanlarda da iyi çalışması için çok dilli (multilingual) bir model seçtik.
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    # 4. Vektör Veritabanı (FAISS) Oluşturma ve Kaydetme
    print("Vektör veritabanı oluşturuluyor...")
    db = FAISS.from_documents(texts, embeddings)
    
    # Oluşturduğumuz veritabanını daha sonra Flask API'de kullanmak üzere kaydediyoruz.
    db.save_local("faiss_index")
    print("İşlem tamam! Veritabanı 'faiss_index' klasörüne kaydedildi.")

if __name__ == "__main__":
    create_vector_db()