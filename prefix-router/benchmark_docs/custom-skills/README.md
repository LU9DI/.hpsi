# Skills reutilizaveis (documento anexado no meio da conversa)

Este documento representa um arquivo anexado depois dos tres documentos
iniciais. Ele descreve habilidades operacionais reutilizaveis que podem
ser consultadas durante uma conversa longa sem repetir instrucoes.

## Habilidades

- revisar: conferir estrutura, nomenclatura e cobertura de testes.
- validar: executar verificacoes locais e interpretar codigos de saida.
- documentar: manter guias curtos, exemplos reproduziveis e sem segredos.
- publicar: seguir o processo manual de deploy com validacao em producao.

## Regras de seguranca

Nunca registrar credenciais, cabecalhos de autorizacao ou chaves de API em
logs, relatorios ou mensagens de erro. Dados sensiveis sao redigidos antes
de qualquer encaminhamento. Relatorios devem expor apenas o necessario.

## Como este documento afeta o contexto

Quando o documento e anexado, o prompt ganha um novo bloco depois dos
documentos base. O cache de prefixo deve preservar o trecho inicial intacto
e invalidar apenas o que mudou quando o arquivo e editado. Este paragrafo
final ocupa alguns blocos adicionais do corpus de benchmark e permanece
estavel entre execucoes.
