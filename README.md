# Análise Semântica da Matriz SWOT

Aplicação em Streamlit para receber um arquivo Excel com **Forças**, **Fraquezas**, **Oportunidades** e **Ameaças**, agrupar palavras, frases e parágrafos semanticamente semelhantes e consolidar cada dimensão em no máximo 15 conceitos.

## O que a aplicação faz

- Lê arquivos `.xlsx` ou `.xls`.
- Identifica automaticamente colunas com nomes como `Força`, `Forças`, `Fraqueza`, `Oportunidades` e `Ameaças`.
- Permite corrigir manualmente a associação das colunas.
- Usa NLTK para limpeza linguística e remoção de palavras pouco informativas.
- Usa o modelo multilíngue `paraphrase-multilingual-MiniLM-L12-v2` para representar semanticamente palavras, frases e parágrafos em português.
- Usa agrupamento hierárquico com distância de cosseno.
- Aplica um limiar de similaridade e, quando necessário, reduz o resultado para o máximo configurado de conceitos, limitado a 15 por dimensão.
- Permite revisar e editar o nome de cada conceito antes de baixar o resultado.
- Gera um Excel completo com matriz consolidada, conceitos, mapeamento bruto e parâmetros.

## Estrutura esperada do Excel

A primeira linha deve conter os nomes das colunas. Exemplo:

| Forças | Fraquezas | Oportunidades | Ameaças |
|---|---|---|---|
| Equipe qualificada | Processos pouco documentados | Expansão para novos mercados | Entrada de novos concorrentes |
| Boa reputação | Dependência de poucos clientes | Uso de inteligência artificial | Mudanças regulatórias |

Cada célula pode conter uma palavra, uma frase ou um parágrafo. Células vazias são ignoradas.

O repositório inclui o arquivo `exemplo_matriz_swot.xlsx`.

## Executar localmente

Recomenda-se Python 3.11.

```bash
git clone URL_DO_SEU_REPOSITORIO
cd swot-streamlit

python -m venv .venv
```

Ative o ambiente virtual.

### Windows

```bash
.venv\Scripts\activate
```

### Linux ou macOS

```bash
source .venv/bin/activate
```

Instale as dependências e execute:

```bash
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

O navegador abrirá a aplicação. Caso não abra automaticamente, use o endereço mostrado no terminal, normalmente `http://localhost:8501`.

## Publicar no GitHub

Crie um repositório vazio no GitHub e execute dentro da pasta do projeto:

```bash
git init
git add .
git commit -m "Aplicação Streamlit para análise SWOT"
git branch -M main
git remote add origin URL_DO_SEU_REPOSITORIO
git push -u origin main
```

## Publicar no Streamlit Community Cloud

1. Entre no Streamlit Community Cloud usando sua conta do GitHub.
2. Selecione **Create app**.
3. Escolha o repositório e a branch `main`.
4. Informe `app.py` como arquivo principal.
5. Em **Advanced settings**, selecione Python 3.11.
6. Conclua a publicação.

Na primeira execução, o servidor precisa baixar o modelo semântico. As execuções seguintes reutilizam o modelo em cache enquanto a instância permanecer ativa.

## Como o agrupamento funciona

1. O NLTK tokeniza os textos e remove stopwords e palavras genéricas.
2. O Sentence Transformers converte cada resposta em um vetor semântico normalizado.
3. O agrupamento hierárquico une respostas próximas usando distância de cosseno.
4. O limiar de similaridade define a proximidade mínima desejada.
5. Se o resultado exceder o máximo configurado, o algoritmo refaz o agrupamento com exatamente esse limite.
6. O sistema sugere um nome curto com base no texto central do grupo e em expressões relevantes obtidas por TF-IDF.
7. O usuário pode revisar os nomes antes de exportar.

### Interpretação do limiar

- `0,80` ou mais: grupos mais específicos e maior quantidade de conceitos.
- `0,72`: ponto inicial equilibrado.
- `0,60` a `0,68`: consolidação mais ampla e menor quantidade de conceitos.

O limite de conceitos pode ser configurado separadamente para cada dimensão, entre 1 e 15.

## Abas do Excel gerado

- **Matriz SWOT**: apresentação visual dos quatro quadrantes, com até 15 conceitos em cada dimensão e suas frequências.
- **Conceitos**: resumo dos grupos, quantidade e exemplos.
- **Mapeamento**: dado bruto, grupo e conceito consolidado.
- **Dados lado a lado**: duas colunas por dimensão, com o dado bruto e o conceito agrupado.
- **Parâmetros**: limiar, limite de conceitos e modelo utilizado.

## Observações importantes

O agrupamento e os nomes dos conceitos são sugestões automáticas. A revisão humana é recomendada, principalmente quando as respostas usam termos internos, siglas ou significados específicos da empresa.

Depois que o modelo é baixado, os textos são processados localmente no servidor da aplicação. O código não utiliza uma API externa de inteligência artificial para enviar os dados da matriz.
