# Projeto filtraai-seo-fix (documentacao de exemplo)

Este conjunto de documentos descreve um projeto ficticio de utilitarios de
SEO usado apenas como corpus reproduzivel para o benchmark de cache de
prefixo. O objetivo e fornecer arquivos reais em disco, somente leitura,
com tamanho suficiente para varias conversas e uma edicao controlada numa
copia temporaria.

## Visao geral

O projeto reune correcoes de meta tags, geracao de sitemap, verificacao de
links internos e relatorios de indexacao. Os scripts rodam em linha de
comando e nao dependem de servicos pagos. Cada comando le uma configuracao
local, aplica uma transformacao deterministica e grava um relatorio em JSON.

## Principios

1. Nenhum comando altera arquivos do repositorio sem uma copia explicita.
2. Toda falha de validacao encerra com codigo diferente de zero.
3. Relatorios incluem entradas, saidas e avisos, sem dados sensiveis.
4. O deploy e manual e documentado passo a passo no arquivo de deploy.

## Uso basico

O operador executa a verificacao local primeiro, revisa os avisos e so
depois segue para a publicacao. Perguntas frequentes tratam de estrutura
de pastas, processo de deploy, validacao em producao e documentos
adicionais de skills reutilizaveis. Este texto existe para ocupar alguns
blocos de cache e permanecer estavel entre execucoes do benchmark.
