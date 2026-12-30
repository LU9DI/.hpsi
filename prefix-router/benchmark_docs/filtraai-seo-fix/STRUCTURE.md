# Estrutura de pastas

A organizacao do projeto separa comandos, biblioteca interna, testes,
configuracoes e documentacao. A arvore abaixo e descritiva e usa apenas
nomes de diretorios, sem caminhos externos.

- commands: ponto de entrada dos comandos de linha de comando.
- lib: funcoes puras de leitura, transformacao e validacao.
- tests: testes automatizados com dados sinteticos e temporarios.
- config: arquivos de exemplo sem credenciais.
- docs: guias de operacao, deploy e solucao de problemas.
- reports: saida gerada localmente, ignorada pelo controle de versao.

## Fluxo de dados

A entrada passa por validacao de esquema, segue para a biblioteca e produz
um relatorio estruturado. Erros de leitura ou escrita sao propagados sem
mascarar a causa. Testes cobrem caminhos felizes e falhas de validacao.

## Convencoes

Arquivos de codigo ficam em UTF-8. Nomes de funcoes usam letras minusculas
e sublinhado. Configuracoes sao explicitas e nunca guardam segredos. Esta
descricao ajuda a responder perguntas sobre a estrutura de pastas citada
nos documentos e ocupa mais alguns blocos do corpus de benchmark.
