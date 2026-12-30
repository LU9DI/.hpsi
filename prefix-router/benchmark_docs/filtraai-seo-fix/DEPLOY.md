# Processo de deploy

O deploy e manual por decisao de seguranca. Nenhum pipeline publica
automaticamente e nenhuma credencial fica armazenada no repositorio.

## Passos

1. Executar os testes locais e a verificacao de configuracao.
2. Gerar o pacote de release com versao e resumo de mudancas.
3. Revisar o relatorio de validacao e confirmar que nao ha avisos abertos.
4. Publicar em ambiente de homologacao e repetir as verificacoes basicas.
5. Validar em producao com uma consulta de leitura e conferir os registros.
6. Registrar a data, a versao e o responsavel pela janela de deploy.

## Reversao

Se a validacao falhar, restaurar a versao anterior e interromper a janela.
O relatorio de incidente deve citar sintomas, horario e acao tomada, sem
incluir tokens, senhas ou cabecalhos de autorizacao. Este documento e a
referencia para perguntas sobre como funciona o deploy e qual e o proximo
passo sugerido pelos documentos: seguir o processo descrito e validar em
producao antes de encerrar a janela.
