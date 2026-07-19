# Sistema de Predição de Risco de Crédito End-to-End (MLOps)

Este repositório contém uma solução completa de Machine Learning para a predição de risco de crédito (inadimplência). O projeto aborda desde a análise exploratória e treinamento do modelo até o empacotamento, deploy em API assíncrona e construção de uma interface para o usuário final utilizando contêineres Docker.

---

## Arquitetura da Solução

A aplicação foi desenhada seguindo o padrão de **sistemas desacoplados**, garantindo escalabilidade e isolamento de dependências:

1. **Backend (API):** Desenvolvido em `FastAPI`, responsável por receber as requisições HTTP, validar os dados de entrada via `Pydantic` e executar a inferência utilizando o modelo XGBoost de forma eficiente.
2. **Frontend (Dashboard):** Desenvolvido em `Streamlit`, oferecendo uma interface limpa onde o usuário pode fazer o upload de payloads em formato JSON e visualizar os cards estatísticos de risco gerados pela API.
3. **Infraestrutura:** Orquestrada via `Docker Compose`, isolando cada serviço em seu próprio contêiner Linux e criando uma rede interna segura para a comunicação entre eles.

---

## Estrutura do Repositório

O diretório está organizado da seguinte forma:

```text
RiscoDeCredito/
├── model/                             # Artefatos do modelo treinado
│   └── modelo_xgboost_inadimplencia.joblib
├── test_data/                         # Payloads JSON para testes em produção
│   └── cliente.json
├── data/                              # Dados tabulares para treinamento do modelo
├── 00-Analysis_and_Modeling.ipynb     # Notebook de EDA, Engenharia de Features e Treinamento
├── app.py                             # API Backend (FastAPI)
├── dashboard.py                       # Interface Frontend (Streamlit)
├── Dockerfile.api                     # Receita do container da API
├── Dockerfile.streamlit               # Receita do container do Streamlit
├── docker-compose.yml                 # Orquestração multicluster dos serviços
└── requirements.txt                   # Dependências Python para o jupyter notebook
```

# Requisitos
Para rodar este projeto, você só precisa ter instalado o Docker ou Docker Desktop com suporte WSL2 (se tiver no Windows)

# Execução
## Clone o repositório
```bash
git clone [https://github.com/seu-usuario/RiscoDeCredito.git](https://github.com/eduardopedro97/RiscoDeCredito.git)
cd RiscoDeCredito
```

## Inicie os serviços com o Docker Compose:
Rode o comando abaixo no terminal da raiz do projeto para construir as imagens e subir os contêineres:
```bash
docker compose up --build
```

## Acesse as aplicações:
Assim que os contêineres iniciarem com sucesso, você poderá acessar:
Interface do Usuário (Streamlit): http://localhost:8501
Documentação Automática da API (Swagger UI): http://localhost:8000/docs
Healthcheck da API: http://localhost:8000/

# Teste:
1. Acesse o painel do Streamlit em http://localhost:8501.

2. Clique em Browse files e selecione o arquivo de teste localizado em test_data/json_test.json.

3. O painel exibirá o conteúdo do JSON enviado.

4. Clique no botão Executar Predição de Risco.

O sistema retornará a probabilidade exata de inadimplência calculada pelo XGBoost e a classificação de risco do cliente.