import requests

# Token'ını buraya yapıştır
TOKEN = "SENIN_TOKENIN_BURAYA"

url = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3"
headers = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json"
}
payload = {
    "inputs": "Merhaba, bu bir test mesajıdır. Beni duyabiliyor musun?"
}

print("Hugging Face sunucusuna doğrudan istek atılıyor...")

try:
    response = requests.post(url, headers=headers, json=payload, timeout=15)
    print(f"Sunucu Yanıt Kodu: {response.status_code}")
    print(f"Sunucudan Gelen Cevap: {response.text}")
except requests.exceptions.RequestException as e:
    print(f"Gerçek Bağlantı Hatası Detayı: {e}")