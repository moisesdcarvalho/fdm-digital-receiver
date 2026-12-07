# Receptor de Canal FDM — Projeto de Filtros Passa-Baixas Discretos

Projeto final da disciplina **TI0116 — Sinais e Sistemas (2026.2)** do curso de Engenharia de Computação da **Universidade Federal do Ceará (UFC)**.

## Objetivo
Projetar e comparar filtros passa-baixas causais em tempo discreto (**FIR de fase linear** e **IIR**) para isolar um canal BPSK ($R_s = 1000\text{ símbolos/s}$, pulso cosseno levantado com $\beta = 0{,}35$, $f_s = 48\text{ kHz}$) transladado para banda base em meio a interferentes adjacentes de alta potência ($+20\text{ dB}$ e $+14\text{ dB}$) e banda de guarda de $150\text{ Hz}$.

## Estrutura do Projeto
- `data/`: arquivos de entrada do grupo (`canal_<grupo>.csv` e `parametros_<grupo>.txt`).
- `src/demodulador.py`: demodulador BPSK com verificação CRC-16 (fornecido).
- `src/etapas_1_a_4.py`: análise espectral ($r[n]$), translação ($v[n]$), máscara e projeto dos filtros FIR (Kaiser) e IIR (Elíptico).
- `src/etapas_5_a_7.py`: filtragem causal, demodulação, estudo de ordem mínimo (BER vs. ordem) e análise comparativa.
- `src/main.py`: pipeline completo executável diretamente a partir dos arquivos de entrada.
- `figures/`: figuras geradas pelos scripts para o relatório e apresentação.
- `report/`: código-fonte LaTeX e relatório final em PDF.
- `slides/`: apresentação em formato pitch.

## Como Executar
```bash
pip install -r requirements.txt
python src/main.py
