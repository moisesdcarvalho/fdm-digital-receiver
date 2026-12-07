import glob
import os
import re
import warnings
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

# PARÂMETROS FIXOS DO SISTEMA (Seção 2 do enunciado)
FS = 48000.0                          # Frequência de amostragem (Hz)
RS = 1000.0                           # Taxa de símbolos BPSK (símbolos/s)
BETA_RC = 0.35                        # Fator de excesso de banda do cosseno levantado
BW_CANAL = (1.0 + BETA_RC) * RS / 2.0 # 675 Hz (borda superior em banda base)
BW_PLANA = (1.0 - BETA_RC) * RS / 2.0 # 325 Hz (faixa plana do pulso)
ESPACAMENTO = 1500.0                  # Espaçamento entre portadoras (Hz)


def carregar_dados(pasta_data="data"):
    """Lê canal_<grupo>.csv e parametros_<grupo>.txt automaticamente."""
    arquivos_csv = sorted(glob.glob(os.path.join(pasta_data, "canal_*.csv")))
    arquivos_txt = sorted(glob.glob(os.path.join(pasta_data, "parametros_*.txt")))

    if not arquivos_csv or not arquivos_txt:
        raise FileNotFoundError(
            f"Coloque canal_G22.csv e parametros_G22.txt dentro de '{pasta_data}/'."
        )

    caminho_csv = arquivos_csv[0]
    caminho_txt = arquivos_txt[0]
    r = np.loadtxt(caminho_csv)

    with open(caminho_txt, "r", encoding="utf-8") as f:
        conteudo = f.read()

    # Extração exata conforme o padrão de parametros_G22.txt
    m_port = re.search(r"Portadoras\s*\(Hz\)\s*:\s*([^\n]+)", conteudo, re.IGNORECASE)
    m_fc = re.search(r"fc\s*=\s*([+-]?\d+(?:\.\d+)?)", conteudo, re.IGNORECASE)
    m_phi = re.search(r"phi\s*=\s*([+-]?\d+(?:\.\d+)?)", conteudo, re.IGNORECASE)

    if not (m_port and m_fc and m_phi):
        raise ValueError(f"Formato inesperado em '{caminho_txt}':\n{conteudo}")

    portadoras = sorted(float(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", m_port.group(1)))
    fc = float(m_fc.group(1))
    phi = float(m_phi.group(1))

    return r, portadoras, fc, phi, os.path.basename(caminho_csv)


def projetar_filtros(fp=675.0, fr=825.0, ap=0.2, ar=40.0, fs=FS):
    """Projeta o filtro FIR (Kaiser) e o filtro IIR (Elíptico SOS) a partir da máscara."""
    nyq = fs / 2.0

    # (a) Filtro FIR de fase linear via janela de Kaiser
    # Usa ar + 0.5 dB como margem de projeto para garantir atenuação real >= 40.0 dB
    delta_f_norm = (fr - fp) / nyq
    n_taps, beta_k = signal.kaiserord(ar + 0.5, delta_f_norm)
    if n_taps % 2 == 0:
        n_taps += 1  # Garante N ímpar (FIR Tipo I) -> atraso inteiro = (N - 1) / 2

    fc_fir = 0.5 * (fp + fr)  # 750 Hz (centro da banda de transição)
    b_fir = signal.firwin(n_taps, fc_fir, window=("kaiser", beta_k), fs=fs)
    atraso_fir = (n_taps - 1) // 2

    # (b) Filtro IIR Elíptico em seções de segunda ordem (SOS)
    ord_iir, wn_iir = signal.ellipord(fp / nyq, fr / nyq, ap, ar)
    sos_iir = signal.ellip(ord_iir, ap, ar, wn_iir, btype="low", output="sos")

    return {
        "fp": fp,
        "fr": fr,
        "ap": ap,
        "ar": ar,
        "b_fir": b_fir,
        "n_taps": n_taps,
        "beta_k": beta_k,
        "atraso_fir": atraso_fir,
        "sos_iir": sos_iir,
        "ord_iir": ord_iir,
    }


def executar_etapas_1_a_4(pasta_data="data", pasta_figuras="figures"):
    os.makedirs(pasta_figuras, exist_ok=True)
    r, portadoras, fc, phi, nome_arquivo = carregar_dados(pasta_data)
    n = np.arange(len(r))

    print("=" * 72)
    print(f"ARQUIVO: {nome_arquivo} | Amostras: {len(r)} ({len(r)/FS:.2f} s)")
    print(f"Portadoras (Hz): {portadoras}")
    print(f"Canal do grupo: fc = {fc:.1f} Hz | phi = {phi:.4f} rad")
    print("=" * 72)

    # ETAPA 1: ANÁLISE ESPECTRAL DE r[n]
    f_r, pxx_r = signal.welch(r, fs=FS, nperseg=8192)
    pxx_r_db = 10.0 * np.log10(pxx_r + 1e-18)

    potencias_db = {}
    for fk in portadoras:
        mascara_plana = (f_r >= fk - BW_PLANA) & (f_r <= fk + BW_PLANA)
        potencias_db[fk] = 10.0 * np.log10(np.mean(pxx_r[mascara_plana]) + 1e-18)

    pot_ref = potencias_db[fc]
    print("\n[ETAPA 1] Densidade Espectral de Potência (PSD) média por canal:")
    for fk in portadoras:
        diff_db = potencias_db[fk] - pot_ref
        tag = " <-- SEU CANAL (G22)" if np.isclose(fk, fc) else ""
        print(f"  f = {fk:7.1f} Hz | PSD = {potencias_db[fk]:6.2f} dB/Hz | Relativo: {diff_db:+6.2f} dB{tag}")

    fig1, ax1 = plt.subplots(figsize=(10, 4.2))
    ax1.plot(f_r, pxx_r_db, color="#1f77b4", lw=1.0, label="PSD estimada de r[n] (Welch)")
    for fk in portadoras:
        if np.isclose(fk, fc):
            ax1.axvspan(fk - BW_CANAL, fk + BW_CANAL, color="green", alpha=0.22, label=f"Seu canal (fc = {fc:.0f} Hz)")
            ax1.axvline(fk, color="green", ls="--", lw=1.2)
        else:
            ax1.axvspan(fk - BW_CANAL, fk + BW_CANAL, color="red", alpha=0.08)
            ax1.axvline(fk, color="gray", ls=":", lw=1.0)

    ax1.set_title("Grupo G22 — Etapa 1: Densidade Espectral de Potência de r[n]")
    ax1.set_xlabel("Frequência (Hz)")
    ax1.set_ylabel("PSD (dB/Hz)")
    ax1.set_xlim(0, 15000)
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right")
    fig1.tight_layout()
    fig1.savefig(os.path.join(pasta_figuras, "etapa1_espectro_r.png"), dpi=300)

    # ETAPA 2: TRANSLAÇÃO PARA BANDA BASE v[n]
    omega_c = 2.0 * np.pi * fc / FS
    v = 2.0 * r * np.cos(omega_c * n + phi)

    f_v, pxx_v = signal.welch(v, fs=FS, nperseg=8192)
    pxx_v_db = 10.0 * np.log10(pxx_v + 1e-18)

    print("\n[ETAPA 2] Destino espectral após multiplicação por 2*cos(Omega_c*n + phi):")
    print(f"  (i)  Seu canal (6000 Hz):         [0.0 Hz, {BW_CANAL:.1f} Hz]")
    print(f"  (ii) Componente em 2*fc:          centro em {2*fc:.1f} Hz [{2*fc-BW_CANAL:.0f}, {2*fc+BW_CANAL:.0f} Hz]")
    for fk in portadoras:
        if not np.isclose(fk, fc):
            f_diff = abs(fk - fc)
            f_soma = fk + fc
            print(
                f"  (iii) Interferente {fk:7.1f} Hz -> "
                f"diferença em {f_diff:6.1f} Hz [{f_diff-BW_CANAL:4.0f}, {f_diff+BW_CANAL:4.0f} Hz] | "
                f"soma em {f_soma:7.1f} Hz [{f_soma-BW_CANAL:5.0f}, {f_soma+BW_CANAL:5.0f} Hz]"
            )
    print(f"  Distância entre bordas (banda de guarda): 825 - 675 = {1500.0 - 2*BW_CANAL:.0f} Hz")

    fig2, (ax2a, ax2b) = plt.subplots(2, 1, figsize=(10, 6.5))
    ax2a.plot(f_v, pxx_v_db, color="#1f77b4", lw=1.0)
    ax2a.axvline(2 * fc, color="purple", ls="--", lw=1.2, label=f"Imagem 2*fc = {2*fc:.0f} Hz")
    ax2a.axvspan(0, BW_CANAL, color="green", alpha=0.25, label="Canal G22 em banda base [0, 675 Hz]")
    ax2a.set_title("Grupo G22 — Etapa 2: Espectro Unilateral Completo de v[n]")
    ax2a.set_xlabel("Frequência (Hz)")
    ax2a.set_ylabel("PSD (dB/Hz)")
    ax2a.set_xlim(0, FS / 2.0)
    ax2a.grid(True, alpha=0.3)
    ax2a.legend(loc="upper right")

    ax2b.plot(f_v, pxx_v_db, color="#1f77b4", lw=1.1)
    ax2b.axvspan(0, 675, color="green", alpha=0.25, label="Canal G22 [0, 675 Hz]")
    ax2b.axvspan(675, 825, color="gold", alpha=0.35, label="Banda de guarda (150 Hz)")
    ax2b.axvspan(825, 2175, color="red", alpha=0.18, label="Vizinhos imediatos (4,5 e 7,5 kHz -> 1,5 kHz)")
    ax2b.axvspan(2325, 3675, color="orange", alpha=0.15, label="Vizinho 9,0 kHz -> 3,0 kHz")
    ax2b.axvspan(3825, 5175, color="brown", alpha=0.12, label="Vizinho 10,5 kHz -> 4,5 kHz")
    ax2b.set_title("Grupo G22 — Etapa 2: Zoom na Banda Base e Vizinhos Transladados")
    ax2b.set_xlabel("Frequência (Hz)")
    ax2b.set_ylabel("PSD (dB/Hz)")
    ax2b.set_xlim(0, 6000)
    ax2b.grid(True, alpha=0.3)
    ax2b.legend(loc="upper right", fontsize=8.5)

    fig2.tight_layout()
    fig2.savefig(os.path.join(pasta_figuras, "etapa2_espectro_v.png"), dpi=300)

    # ETAPAS 3 E 4: MÁSCARA E PROJETO DOS FILTROS FIR E IIR
    filtros = projetar_filtros(fp=675.0, fr=825.0, ap=0.2, ar=40.0, fs=FS)
    b_fir = filtros["b_fir"]
    sos_iir = filtros["sos_iir"]

    w, h_fir = signal.freqz(b_fir, [1.0], worN=65536, fs=FS)
    _, h_iir = signal.sosfreqz(sos_iir, worN=65536, fs=FS)

    mag_fir_db = 20.0 * np.log10(np.abs(h_fir) + 1e-18)
    mag_iir_db = 20.0 * np.log10(np.abs(h_iir) + 1e-18)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, gd_fir = signal.group_delay((b_fir, [1.0]), w=w, fs=FS)
        gd_iir = np.zeros_like(w)
        for sec in sos_iir:
            _, gd_sec = signal.group_delay((sec[:3], sec[3:]), w=w, fs=FS)
            gd_iir += gd_sec

    idx_pass = w <= filtros["fp"]
    idx_stop = w >= filtros["fr"]

    ripple_fir = np.max(np.abs(mag_fir_db[idx_pass]))
    aten_fir = -np.max(mag_fir_db[idx_stop])

    ripple_iir = np.max(np.abs(mag_iir_db[idx_pass]))
    aten_iir = -np.max(mag_iir_db[idx_stop])

    print("\n[ETAPA 4] Verificação dos Filtros Projetados:")
    print(
        f"  FIR Kaiser (N={filtros['n_taps']}, beta={filtros['beta_k']:.4f}, atraso={filtros['atraso_fir']} amostras): "
        f"ondulação máx = {ripple_fir:.4f} dB | atenuação mín = {aten_fir:.2f} dB"
    )
    print(
        f"  IIR Elíptico (ordem={filtros['ord_iir']}, seções SOS={sos_iir.shape[0]}): "
        f"ondulação máx = {ripple_iir:.4f} dB | atenuação mín = {aten_iir:.2f} dB"
    )

    fig4, axs = plt.subplots(3, 1, figsize=(10, 9.5), sharex=True)

    axs[0].plot(w, mag_fir_db, label=f"FIR Kaiser (N = {filtros['n_taps']})", lw=1.3)
    axs[0].plot(w, mag_iir_db, label=f"IIR Elíptico (ordem = {filtros['ord_iir']})", lw=1.3)
    axs[0].plot([0, 675, 675], [-0.2, -0.2, -90], "k--", lw=1.1, label="Máscara (Ap=0,2 dB; Ar=40 dB)")
    axs[0].plot([0, 825, 825, 3000], [0.2, 0.2, -40, -40], "k--", lw=1.1)
    axs[0].set_ylabel("Magnitude (dB)")
    axs[0].set_ylim(-75, 5)
    axs[0].set_title("Grupo G22 — Etapa 4: Verificação da Máscara, Fase e Atraso de Grupo")
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(loc="upper right")

    axs[1].plot(w, np.unwrap(np.angle(h_fir)), label="FIR Kaiser (fase linear)", lw=1.3)
    axs[1].plot(w, np.unwrap(np.angle(h_iir)), label="IIR Elíptico (fase não linear)", lw=1.3)
    axs[1].set_ylabel("Fase (rad)")
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(loc="upper right")

    axs[2].plot(w, gd_fir, label=f"FIR Kaiser (constante = {filtros['atraso_fir']} amostras)", lw=1.3)
    axs[2].plot(w, gd_iir, label="IIR Elíptico (variável na banda)", lw=1.3)
    axs[2].axvspan(0, 675, color="green", alpha=0.12, label="Faixa do sinal [0, 675 Hz]")
    axs[2].set_ylabel("Atraso de grupo (amostras)")
    axs[2].set_xlabel("Frequência (Hz)")
    axs[2].set_xlim(0, 2500)
    axs[2].set_ylim(0, max(filtros["atraso_fir"] * 1.2, 420))
    axs[2].grid(True, alpha=0.3)
    axs[2].legend(loc="upper right")

    fig4.tight_layout()
    fig4.savefig(os.path.join(pasta_figuras, "etapa4_resposta_filtros.png"), dpi=300)
    plt.show()

    return r, v, fc, phi, filtros


if __name__ == "__main__":
    executar_etapas_1_a_4()
