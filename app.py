from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib


# 1. Definimos o contrato do JSON usando Pydantic para validação do tipo de dados
class PayloadCliente(BaseModel):
    # Ordenado conforme a expectativa do modelo treinado
    valor_credito: float = Field(..., description="Valor solicitado para crédito", ge=0)
    valor_bem: float = Field(..., description="Valor do patrimônio/bem informado", ge=0)
    valor_parcela: float = Field(..., description="Valor da parcela", ge=0)
    sexo: int = Field(..., description="Sexo codificado conforme utilizado no treinamento do modelo")
    qtd_membros_familia: int = Field(..., description="Quantidade de membros da família", ge=1)
    renda_anual: float = Field(..., description="Renda anual", ge=0)
    possui_carro: bool = Field(..., description="Indica se o cliente possui carro")
    possui_imovel: bool = Field(..., description="Indica se o cliente possui imóvel")
    nota_regiao_cliente: float = Field(..., description="Nota da região do cliente")
    idade: int = Field(..., description="Idade do cliente", ge=18, le=120)
    qtd_contratos_anteriores: int = Field(..., description="Quantidade de contratos anteriores", ge=0)
    qtd_recusados_anteriores: int = Field(..., description="Quantidade de propostas recusadas anteriormente", ge=0)
    media_valor_credito_ant: float = Field(..., description="Média dos valores de crédito anteriores", ge=0)
    total_credito_ant: float = Field(..., description="Valor total de créditos anteriores", ge=0)
    dias_desde_ultimo_contrato: int = Field(..., description="Dias desde o último contrato", ge=0)
    media_qtd_parcelas_ant: float = Field(..., description="Média de parcelas dos contratos anteriores", ge=0)
    taxa_aprovacao_hist: float = Field(..., description="Taxa histórica de aprovação", ge=0)
    max_dias_atraso_hist: int = Field(..., description="Maior atraso histórico em dias", ge=0)
    media_dias_atraso_hist: float = Field(..., description="Média de dias de atraso", ge=0)
    qtd_parcelas_atrasadas_hist: int = Field(..., description="Quantidade histórica de parcelas atrasadas", ge=0)
    qtd_parcelas_atraso30_hist: int = Field(..., description="Quantidade histórica de parcelas com atraso superior a 30 dias", ge=0)
    total_parcelas_hist: int = Field(..., description="Quantidade total de parcelas no histórico", ge=0)
    pct_parcelas_atrasadas: float = Field(..., description="Percentual de parcelas atrasadas", ge=0)
    nivel_educacao_num: int = Field(..., description="Nível de educação codificado numericamente", ge=0)
    tipo_renda_Maternity_leave: int = Field(..., ge=0, le=1)
    tipo_renda_Pensioner: int = Field(..., ge=0, le=1)
    tipo_renda_State_servant: int = Field(..., ge=0, le=1)
    tipo_renda_Student: int = Field(..., ge=0, le=1)
    tipo_renda_Unemployed: int = Field(..., ge=0, le=1)
    tipo_renda_Working: int = Field(..., ge=0, le=1)
    estado_civil_Married: int = Field(..., ge=0, le=1)
    estado_civil_Separated: int = Field(..., ge=0, le=1)
    estado_civil_Single_not_married: int = Field(..., ge=0, le=1)
    estado_civil_Widow: int = Field(..., ge=0, le=1)
    tipo_moradia_House_apartment: int = Field(..., ge=0, le=1)
    tipo_moradia_Municipal_apartment: int = Field(..., ge=0, le=1)
    tipo_moradia_Office_apartment: int = Field(..., ge=0, le=1)
    tipo_moradia_Rented_apartment: int = Field(..., ge=0, le=1)
    tipo_moradia_With_parents: int = Field(..., ge=0, le=1)
    ocupacao_freq: float = Field(..., description="Frequência/codificação da ocupação")
    tipo_organizacao_freq: float = Field(..., description="Frequência/codificação do tipo de organização")

# 2. Inicializamos o app FastAPI
app = FastAPI(
    title="API de Risco de Crédito", 
    description="Interface de produção para predição de inadimplência."
)

# Leitura do nosso modelo treinado no notebook 00-Analysis_and_Modeling.ipynb
modelo_xgb = joblib.load('./model/modelo_xgboost_inadimplencia.joblib')

@app.get("/")
def read_root():
    return {"status": "Online", "versao": "1.0.0"}


# 3. POST que receberá o JSON do Streamlit
@app.post("/predict")
def predizer_risco(cliente: PayloadCliente):
    try:
        # Convertemos o payload recebido em um DataFrame do Pandas
        dados_input = pd.DataFrame([cliente.model_dump()])
        
        # Executando a predição da probabilidade de inadimplência (Classe 1)
        probabilidade = modelo_xgb.predict_proba(dados_input)[0][1]
        
        # Regra de decisão para o cliente com 3 faixas de interesse
        if probabilidade < 0.5:
            classificacao = 'Aprovado'
        elif probabilidade >= 0.5 and probabilidade < 0.6:
            classificacao = 'Indicado para Revisão da Equipe de Crédito'
        elif probabilidade > 0.6:
            classificacao = 'Reprovado'
        
        return {
            "probabilidade_inadimplencia": float(round(probabilidade, 4)),
            "classificacao": classificacao
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro interno no modelo: {str(e)}")