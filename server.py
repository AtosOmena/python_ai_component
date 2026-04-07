
from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# 1. Carregar o modelo salvo
model = joblib.load('modelo_categorias.pkl')

# 2. Inicializar o FastAPI
app = FastAPI(title="Classificador de Categorias")

# 3. Definir a estrutura da requisição
class Item(BaseModel):
    text: str

# 4. Criar o endpoint de predição
@app.post("/predict")
def predict_category(item: Item):
    # O modelo espera uma lista ou array, por isso passamos [item.text]
    prediction = model.predict([item.text])
    
    # Retornar a classe predita
    return {
        "input_text": item.text,
        "category": prediction[0]
    }

# Para rodar: uvicorn main:app --reload