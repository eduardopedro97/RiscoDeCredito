import streamlit as st
import requests
import json

st.set_page_config(page_title="Portal de Crédito - MLOps", layout="centered")

st.title("Análise de Risco de Crédito 📊")
st.subheader("Upload de Payload de Clientes")

# Componente para Upload do arquivo JSON
arquivo_carregado = st.file_uploader("Escolha o arquivo JSON do cliente", type=["json"])

if arquivo_carregado is not None:
    try:
        # Lendo e decodificando o JSON enviado
        payload = json.load(arquivo_carregado)
        
        st.write("### Conteúdo do Payload Enviado:")
        st.json(payload)
        
        # Botão para executar a predicao
        if st.button("Executar Predição de Risco"):
            
            #'api' será o nome dado no Docker Compose
            url_api = "http://api:8000/predict" 
            
            with st.spinner("Enviando dados para o modelo XGBoost na API..."):
                resposta = requests.post(url_api, json=payload)
                
            if resposta.status_code == 200:
                resultado = resposta.json()
                
                st.success("Predição realizada com sucesso!")
                
                # Formatando a exibição dos resultados em cards
                col1, col2 = st.columns(2)
                col1.metric(label="Probabilidade de Inadimplência", value=f"{resultado['probabilidade_inadimplencia'] * 100:.2f}%")
                
                # Alerta visual baseado no resultado
                if resultado['classificacao'] == "Reprovado":
                    col2.error(f"Status: {resultado['classificacao']}")
                elif resultado['classificacao'] == "Indicado para Revisão da Equipe de Crédito":
                    col2.warning(f"Status: {resultado['classificacao']}")
                else: #Aprovado
                    col2.success(f"Status: {resultado['classificacao']}")
            else:
                st.error(f"Erro na API (Status {resposta.status_code}): {resposta.text}")
                
    except Exception as e:
        st.error(f"Erro ao processar o arquivo JSON: {e}")