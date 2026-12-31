# Lista de Exercícios: Simulação de Detectores com Geant4

F056: Métodos Computacionais em Física de Altas Energias
Matheus Rodrigues Santos (RA 213327)

O **relatório**, com as respostas, figuras e discussão, está em
[`relatorio/relatorio.pdf`](relatorio/relatorio.pdf).

## Conteúdo

```
10_geant4_calorimetro/
|-- README.md
|-- .gitignore
|-- relatorio/            # relatório (relatorio.pdf e relatorio.tex)
|-- figuras/              # figuras do relatório
|-- macros/               # macros .mac usadas
|-- B4a/                  # exemplo basic/B4/B4a do Geant4 11.5.0, com os arquivos modificados
|-- analise_perfil.py     # script Python do Exercício 2
`-- figuras_ex1.py        # adiciona título, legenda e escala às imagens do Exercício 1
```

## Arquivos modificados do B4a

As alterações estão marcadas no código com o comentário `[Lista Geant4]`.

- `src/DetectorConstruction.cc`: material do absorvedor (Exercício 1c). Em vez de manter duas
  versões do arquivo, o material passou a ser lido da variável de ambiente `B4_ABSORBER` (padrão
  `G4_Pb`):
  ```cpp
  // Antes: auto absorberMaterial = G4Material::GetMaterial("G4_Pb");
  G4String absorberName = "G4_Pb";
  if (const char* abs = std::getenv("B4_ABSORBER")) absorberName = abs;
  auto absorberMaterial = G4Material::GetMaterial(absorberName);
  ```
  Para usar água: `export B4_ABSORBER=G4_WATER` (sem recompilar). O programa também imprime X0 e
  λ_I dos materiais.
- `src/RunAction.cc`: saída em CSV (`calo_output_*.csv`) e criação da ntuple `CaloHits` (id 1),
  com as colunas `Edep_MeV, Layer, x, y, z, EventID, Volume` (Volume: 0 para absorvedor, 1 para
  gap).
- `src/SteppingAction.cc`: preenche a ntuple `CaloHits`, um registro por passo com deposição de
  energia. As camadas vão de 0 a 9.
- `src/EventAction.cc`: índice explícito da ntuple original, agora que há duas.

## Compilação

Com o Geant4 11 instalado e o ambiente carregado (`source geant4.sh`):

```bash
mkdir B4a-build && cd B4a-build
cmake ../B4a
make -j4
cd ..
```

## Execução

As macros devem ser executadas de dentro de `macros/` (elas incluem `vis_offscreen.mac`).

**Exercício 1** (figuras das trajetórias, 1 evento de 10 GeV por partícula):
```bash
cd macros
for MAT in G4_Pb G4_WATER; do
  for P in eletron proton alfa; do
    B4_ABSORBER=$MAT ../B4a-build/exampleB4a -m ${P}_10GeV.mac -t 1
  done
done
mkdir -p ../figuras/trajetorias_brutas && mv *_10GeV_*.png ../figuras/trajetorias_brutas/
cd .. && python3 figuras_ex1.py
```
As imagens foram geradas sem janela gráfica, com o driver `TSG_OFFSCREEN` do Geant4
(`macros/vis_offscreen.mac`). Numa máquina com OpenGL, pode-se usar `/vis/open OGL 600x600-0+0` e
`/vis/ogl/export <nome>.png`, como no roteiro da lista.

**Exercício 2** (1000 elétrons de 10 GeV, Pb e água):
```bash
for MAT in G4_Pb G4_WATER; do
  mkdir -p resultados/$MAT && cd resultados/$MAT
  B4_ABSORBER=$MAT ../../B4a-build/exampleB4a -m ../../macros/perfil_1000e.mac -t 2
  cd ../..
done

python3 analise_perfil.py -i 'resultados/G4_Pb/calo_output_nt_CaloHits_t*.csv' \
        -o figuras/perfil_Pb --material G4_Pb --neventos 1000
python3 analise_perfil.py -i 'resultados/G4_WATER/calo_output_nt_CaloHits_t*.csv' \
        -o figuras/perfil_agua --material G4_WATER --neventos 1000
python3 analise_perfil.py --comparar figuras/perfil_Pb.json figuras/perfil_agua.json \
        -o figuras/comparacao_Pb_agua
```

**Relatório:** `cd relatorio && pdflatex relatorio.tex && pdflatex relatorio.tex`

Dependências Python: `numpy`, `pandas`, `scipy`, `matplotlib`. As sementes do gerador são fixas nas
macros. Os CSV da simulação (cerca de 1 GB) e o diretório de build não são versionados (ver
`.gitignore`).
