# Lista de Exercícios: Monte Carlo e Ajuste de Curvas com Minuit

F056: Métodos Computacionais em Física de Altas Energias
Matheus Rodrigues Santos (RA 213327)

## Conteúdo

```
lista_montecarlo_ajuste/
|-- README.md
|-- problema1_2_aceita_rejeita.py   # Problemas 1 e 2
|-- ajuste_higgs_melhorado.py       # Problema 3 (versão modificada de ajuste_higgs_v2.py)
`-- figuras/
```

## Dependências e execução

Dependências: `numpy`, `scipy`, `matplotlib`, `iminuit` e PyROOT. Para ler o arquivo ROOT, o programa
usa PyROOT (`ROOT.RDataFrame`) quando disponível; sem PyROOT, ele lê o arquivo com `uproot`
(`pip install uproot`).

```bash
pip install numpy scipy matplotlib iminuit      # PyROOT vem da instalação do ROOT

# Problemas 1 e 2 (cerca de 10 s)
python3 problema1_2_aceita_rejeita.py

# Problema 3 (cerca de 1 min). O arquivo pythia_higgs.root NÃO está no repositório:
python3 ajuste_higgs_melhorado.py ../Exemplos/Estatistica/Example_2_Higgs/pythia_higgs.root
```

As figuras são gravadas em `figuras/`. A semente do gerador é fixa, então os números abaixo podem
ser reproduzidos.

---

# Parte I: Método de Monte Carlo

## Problema 1: aceitação-rejeição

A função `random_pdf(pdf, N, x_min, x_max, f_max=None)` recebe qualquer PDF vetorizável definida
pelo usuário e devolve **as N amostras aceitas e o número total de pares (x, y) sorteados**. A
única fonte de aleatoriedade é o gerador uniforme (`numpy.random.Generator.uniform`). Os pares são
sorteados em lotes para acelerar o cálculo, mas a contagem para exatamente no N-ésimo par aceito,
como num sorteio feito um par por vez. Quando `f_max` não é fornecido, ele é estimado
numericamente como 1,01 × max PDF(x) numa grade fina.

Observação sobre o esqueleto do enunciado: nele, `y` é sorteado em [0, 1], e não em [0, f_max].
Para a gaussiana padrão (f_max = 0,399) isso continua correto, porque 1 ≥ max PDF, mas a eficiência
cai de 0,251 para 0,100 (medi 0,1002). Além disso, `n_tries += 2` conta números uniformes, e não
pares. Na minha implementação, y é sorteado em [0, f_max] e os pares são contados.

Teste com outra PDF, (2/π) sin²x em [0, π], com N = 10⁴: foram sorteados 20307 pares,
ε = 0,4924 (esperada 0,4950), e o histograma é compatível com a PDF (χ²/ndof = 29,5/37).

![sin2](figuras/sin2_aceita_rejeita.png)

## Problema 2: teste com Gauss(0, 1)

**(a)** No intervalo [−5, 5], com f_max = 1/√(2π) = 0,39894:

- **foram sorteados 40145 pares (x, y)**, ou seja, 80290 números uniformes, para obter 10⁴ números;
- ε = 10⁴ / 40145 = **0,2491**, compatível com o valor esperado
  ε_esperada = ∫PDF dx / ((x_max − x_min) f_max) = 0,99999943 / (10 × 0,39894) = **0,2507**
  (a flutuação estatística de ε é ≈ 0,002);
- a amostra tem média 0,014 e desvio padrão 1,005 (os valores esperados são 0 e 1). O χ² entre o
  histograma e a PDF é 21,0/25.

![gauss](figuras/gauss_aceita_rejeita.png)

**(b)** Dependência com o intervalo:

| intervalo | pares sorteados | ε medida | ε esperada |
|---|---|---|---|
| [−3, 3] | 23820 | 0,4198 | 0,4166 |
| [−5, 5] | 39434 | 0,2536 | 0,2507 |
| [−10, 10] | 79532 | 0,1257 | 0,1253 |

A integral da gaussiana no intervalo é praticamente 1 a partir de ±3σ, enquanto a área do
retângulo (x_max − x_min) f_max cresce linearmente com a largura. Por isso **a eficiência cai
aproximadamente como 1/L**: dobrar o intervalo dobra o número de sorteios. Quase todos os pontos
sorteados nas caudas, onde a PDF é praticamente nula, são rejeitados. Para PDFs muito concentradas,
ou definidas em intervalos largos, o método fica ineficiente, e o melhor é usar uma função
envelope mais próxima da PDF ou o método da transformada inversa.

**Distribuição de N_sorteios:** repeti o sorteio de 10⁴ eventos 100 vezes no intervalo [−5, 5].
O número de pares necessário para obter N sucessos com probabilidade ε segue uma **binomial
negativa**, com média N/ε = 39894 e desvio padrão √(N(1−ε))/ε = 345. As 100 repetições deram
⟨N_sorteios⟩ = 39885 e desvio padrão 340, de acordo com a previsão.

![nsorteios](figuras/nsorteios_distribuicao.png)

---

# Parte II: Ajuste de curvas com Minuit

## Problema 3: melhorando o ajuste

A amostra tem **322283 eventos** em [50, 400] GeV. O programa imprime os resultados de todos os
ajustes.

### Programa original

![original](figuras/ajuste_original.png)

O programa original faz duas coisas que dão resultados incompatíveis entre si:

- **ML (µ₀ = 125):** µ = 115,52 ± 0,12 GeV, σ = 3,78 ± 0,08 GeV, s = 8653 ± 227;
- **χ² Neyman, 1000 bins (µ₀ = 92):** µ = 74,94 GeV, σ = 25,6 GeV, s = 207193 ± **2**, b_BW ≈ 0.

No ajuste de χ², a gaussiana deixa de ser um "sinal" e passa a descrever o próprio pico do Z,
enquanto a Breit-Wigner fica com rendimento nulo. Isso é consequência direta do ponto (2). A
incerteza de ±2 em s também não tem sentido: o parâmetro está correlacionado com b_BW, que está
encostado no limite inferior (0), e o HESSE dá um erro artificial. O gráfico de resíduos mostra
que nenhum dos dois ajustes descreve os dados: há desvios de mais de 5σ em quase todo o espectro.

### (1) Variância do qui-quadrado

Com 1000 bins de 0,35 GeV, a cauda acima de ~250 GeV tem poucas contagens por bin (de ~5 a ~35).
Usar σᵢ² = max(nᵢ, 1) (χ² de Neyman) dá **mais peso aos bins que flutuaram para baixo** e menos
aos que flutuaram para cima. O resultado é um viés sistemático: a previsão é puxada para baixo e o
rendimento total é subestimado. O max(nᵢ, 1) também atribui σ = 1 a bins vazios, o que não tem
base estatística.

Implementei e comparei três alternativas:

- **(b) Pearson, σᵢ² = νᵢ:** a variância vem do modelo, e não da flutuação observada. Esse χ²
  tende a superestimar levemente o rendimento, e o efeito é menor que no de Neyman;
- **(c) Poisson binado (χ² de Baker-Cousins),**
  χ²_BC = 2 Σ [νᵢ − nᵢ + nᵢ ln(nᵢ/νᵢ)]: é a razão de verossimilhanças entre o modelo e o modelo
  saturado. Vale para qualquer número de contagens (bins vazios incluídos), coincide com o
  ajuste não binado no limite de bins finos e se comporta assintoticamente como um χ², por isso
  serve também como teste de qualidade;
- além disso, a previsão de cada bin passou a ser a **integral do modelo no bin** (calculada com
  as CDFs analíticas), e não ν(centro) × Δm, o que elimina o viés de bins largos.

Com 175 bins (2 GeV) e sinal gaussiano:

| custo | µ (GeV) | σ (GeV) | s | χ²/ndof |
|---|---|---|---|---|
| ML não binada (referência) | 115,52 ± 0,12 | 3,78 ± 0,08 | 8653 ± 227 | n/a |
| Neyman | 115,05 ± 0,11 | 4,07 ± 0,07 | 11189 ± 238 | 14656/168 |
| Pearson | 115,71 ± 0,13 | 3,54 ± 0,09 | 7439 ± 222 | 13430/168 |
| Poisson (Baker-Cousins) | 115,49 ± 0,12 | 3,73 ± 0,08 | 8570 ± 228 | 13991/168 |

Neyman e Pearson desviam em sentidos opostos (s ≈ +30% e −14%), e o Poisson binado reproduz o
ajuste não binado dentro de uma fração da incerteza. **Para dados binados, recomendo o Poisson
binado; quando o custo computacional permite, o ajuste não binado é o mais adequado.**

### (2) Valores iniciais

Todos os ajustes da versão melhorada partem do mesmo µ₀ = 125 GeV. O estudo de dependência com µ₀
deu o seguinte:

| µ₀ (GeV) | ML: µ | ML: −ln L | Neyman 1000 bins: µ | Poisson 175 bins: µ |
|---|---|---|---|---|
| 92 | 76,24 | −2214054 | 74,94 | 76,21 |
| 110 | 115,52 | −2212276 | 114,92 | 115,49 |
| 125 | 115,52 | −2212276 | 114,92 | 115,49 |
| 140 | 115,52 | −2212276 | 114,92 | 76,21 |
| 200 | 75,48 | −2214749 | 74,94 | 75,48 |

**O resultado depende do valor inicial**: a função de custo tem pelo menos dois mínimos locais. No
primeiro, a gaussiana (µ ≈ 115, σ ≈ 4) descreve o sinal. No segundo, uma gaussiana larga
(µ ≈ 75, σ ≈ 25) absorve o pico do Z. O mínimo "do Z" tem −ln L **menor** (melhor) por cerca de
2500 unidades. Ou seja, o ajuste com µ₀ = 125 não encontra o mínimo global, e o valor do
parâmetro "sinal" depende da escolha do usuário. Esse comportamento já indica que o modelo é
inadequado (ver (3) e (6)). O Minuit marca todos esses ajustes como válidos, porque cada um é um
mínimo local legítimo, então `fit.valid` sozinho não detecta o problema.

### (3) Qualidade do ajuste

A versão melhorada imprime χ²/ndof e o p-valor de todos os ajustes. Para o ajuste não binado, a
qualidade é avaliada com o χ² de Baker-Cousins em bins de 2 GeV. O programa **é interrompido**
(`sys.exit`) se `fit.valid` for falso após uma segunda tentativa do MIGRAD, em vez de apenas
emitir um aviso.

O modelo original (gaussiana + BW fixa + exponencial) tem **χ²/ndof = 13992/168 ≈ 83, com
p-valor = 0**. O modelo está claramente errado, e as incertezas estatísticas dos parâmetros
(±0,12 GeV em µ) não têm significado nessas condições.

### (4) Dependência com NBINS

| NBINS | χ² Neyman (original): µ / σ / s | χ² Poisson: µ / σ / s | χ²/ndof (Poisson) |
|---|---|---|---|
| 50 | 114,35 / 4,13 / 10936 | 113,82 / 1,94 / 7959 | 292,2 |
| 100 | 115,06 / 4,20 / 11094 | 115,43 / 3,64 / 8422 | 144,5 |
| 175 | 115,05 / 4,12 / 11196 | 115,49 / 3,73 / 8570 | 83,3 |
| 350 | 115,05 / 4,10 / 11256 | 115,53 / 3,76 / 8631 | 41,6 |
| 500 | 114,94 / 4,02 / 11189 | 115,48 / 3,76 / 8599 | 30,9 |
| 700 | 114,99 / 4,04 / 11280 | 115,52 / 3,77 / 8645 | 21,8 |
| 1000 | 114,92 / 3,97 / 11258 | 115,51 / 3,77 / 8636 | 16,8 |
| **ML** | **115,52 ± 0,12 / 3,78 ± 0,08 / 8653 ± 227** | | |

As incertezas típicas são ±0,12 GeV em µ, ±0,08 GeV em σ e ±230 em s (o programa imprime todas).

![nbins](figuras/dependencia_nbins.png)

O que se observa:

- **Bins grossos (50 bins de 7 GeV)** são maiores que a largura do sinal (σ ≈ 4 GeV), e a
  informação sobre a forma se perde: σ e s ficam mal determinados (σ = 1,9 ± 1,2 GeV no Poisson).
- **A partir de ~100 bins**, o Poisson binado fica estável e coincide com a ML não binada (que
  não depende de NBINS) dentro de uma fração de σ. O Neyman do programa original fica
  sistematicamente deslocado (µ ≈ 0,5 GeV abaixo e s ≈ 30% acima). Esse viés não diminui com
  mais bins, porque é do próprio estimador.
- O χ²/ndof diminui com NBINS só porque o ndof cresce: o χ² total muda pouco (~14000), e o
  p-valor é sempre 0. Um χ²/ndof "aceitável" com bins muito finos (16,8 com 1000 bins) não
  significa um modelo melhor: com bins finos o teste perde poder. Por isso a qualidade é avaliada
  com binagem fixa (2 GeV).

### (5) Pico da Breit-Wigner livre

Com m_BW livre (ML não binada):

- m_BW = **77,23 ± 0,14 GeV**, 99σ abaixo de 91 GeV;
- −2Δln L = **10570** a favor do pico livre (1 parâmetro a mais, p ≈ 0), e χ²/ndof cai de 83 para
  21;
- µ = 113,46 ± 0,09 GeV, σ = 5,88 GeV, s = 22529 ± 314 (o rendimento do sinal quase triplica).

A melhora é enorme, mas o valor de m_BW não é físico: a Breit-Wigner se desloca para baixo para
descrever a **cauda assimétrica de baixa massa** do Z → bb̄. A massa reconstruída do par bb̄ perde
energia para a radiação de estado final (FSR), para neutrinos de decaimentos semileptônicos do b e
para a parte fora do cone. O espectro do Z tem uma **borda abrupta em ~91 GeV** e uma cauda longa
para massas menores, e o do Higgs tem o mesmo formato, com borda em ~125 GeV. Isso também explica
o sinal em µ ≈ 115 GeV, e não em 125 GeV: a gaussiana estreita pega apenas a borda do pico do
Higgs. Fixar o pico em 91 GeV é fisicamente correto para uma BW, mas a BW simétrica não é a forma
certa para esta componente.

### (6) Outra forma para o sinal e o background

O espectro mostra que o pico do Higgs e o do Z não são gaussianos nem Breit-Wigner simétricas. Os
dois têm uma **borda abrupta** do lado de alta massa (~125 e ~91 GeV) e uma cauda longa para
massas menores, pela perda de energia na reconstrução do par bb̄ (item 5). A proposta é:

- sinal H → bb̄: **gaussiana assimétrica** (larguras σ_L à esquerda e σ_R à direita do pico);
- Z → bb̄: outra gaussiana assimétrica, no lugar da Breit-Wigner;
- background contínuo: **duas exponenciais**, uma suave (tt̄) e uma acentuada (QCD).

Resultado (ML estendida não binada; qualidade por Baker-Cousins em bins de 2 GeV):

| modelo | parâmetros | −2Δln L | χ²/ndof | µ (GeV) | s |
|---|---|---|---|---|---|
| original (gaussiana + BW(91) + exp) | 7 | 0 | 13992/168 = 83 | 115,52 ± 0,12 | 8653 ± 227 |
| **proposto (2 gaussianas assimétricas + 2 exp)** | 12 | **−13542** | **573/163 = 3,5** | 116,64 ± 0,18 | 83963 ± 2511 |

O ajuste dá σ_L ≈ 29 GeV e σ_R ≈ 4,7 GeV para o Higgs, ou seja, a cauda longa à esquerda e a borda
abrupta à direita que se veem nos dados. As exponenciais têm τ ≈ 77 GeV e ≈ 20 GeV. A melhora é
grande: χ²/ndof cai de 83 para 3,5, e −2Δln L = 13542 com só 5 parâmetros a mais
(ΔAIC = −13532). Os resíduos ficam em ±2–3σ em quase todo o intervalo; os maiores desvios
restantes estão nas bordas em 91 e 125 GeV, onde a gaussiana assimétrica ainda não reproduz
perfeitamente a forma.

![melhorado](figuras/ajuste_melhorado.png)

O rendimento do sinal muda de 8,7 mil para 84 mil eventos: com o modelo original, a gaussiana
estreita captura só a borda do pico, e o resto do sinal é absorvido pela Breit-Wigner. A incerteza
estatística de ±227 não cobre essa diferença, que é **sistemática, de modelagem**. A conclusão
principal é que, aqui, o fator dominante não é a escolha entre χ² e verossimilhança, nem o número
de bins: é a **forma do modelo**. Os testes de qualidade (χ²/ndof, p-valor, resíduos) são o que
permite identificar o problema.
