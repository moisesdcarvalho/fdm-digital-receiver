from demodulador import demodula  # Função fornecida pela disciplina


def executar_etapas_5_a_7(r, v, filtros, pasta_figuras="figures"):
    os.makedirs(pasta_figuras, exist_ok=True)
    fp, fr, ap, ar = filtros["fp"], filtros["fr"], filtros["ap"], filtros["ar"]
    b_fir, sos_iir = filtros["b_fir"], filtros["sos_iir"]
    n_taps_ref, beta_k = filtros["n_taps"], filtros["beta_k"]
    atraso_fir = filtros["atraso_fir"]
    ord_iir_ref = filtros["ord_iir"]
    nyq = FS / 2.0

    # =========================================================================
    # ETAPA 5: RECEPÇÃO E DECODIFICAÇÃO
    # =========================================================================
    y_fir = signal.lfilter(b_fir, [1.0], v)
    y_iir = signal.sosfilt(sos_iir, v)

    # Atraso do IIR estimado pela média do atraso de grupo na faixa plana [0, 325 Hz]
    w, _ = signal.sosfreqz(sos_iir, worN=65536, fs=FS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gd_iir = np.zeros_like(w)
        for sec in sos_iir:
            _, gd_sec = signal.group_delay((sec[:3], sec[3:]), w=w, fs=FS)
            gd_iir += gd_sec

    atraso_iir = int(round(np.mean(gd_iir[w <= BW_PLANA])))

    textos_fir, crc_fir, bits_ref = demodula(y_fir, atraso_fir)
    textos_iir, crc_iir, bits_iir = demodula(y_iir, atraso_iir)

    print("\n" + "=" * 72)
    print("[ETAPA 5] Recepção e Demodulação:")
    print(f"  FIR (N={n_taps_ref}, atraso={atraso_fir} amostras):")
    print(f"    CRC-16 OK: {crc_fir}")
    print(f"    Texto:     {textos_fir[0]}")
    print(f"  IIR (ordem={ord_iir_ref}, atraso={atraso_iir} amostras):")
    print(f"    CRC-16 OK: {crc_iir} | BER vs FIR: {np.mean(bits_iir != bits_ref):.6f}")
    print(f"    Texto:     {textos_iir[0]}")

    # =========================================================================
    # ETAPA 6: ESTUDO DE ORDEM E PONTO DE FALHA
    # =========================================================================
    # (a) Varredura de N (ímpar) para o filtro FIR Kaiser
    ns_fir = np.arange(n_taps_ref, 50, -2)
    bers_fir = []
    crcs_fir = []
    for N in ns_fir:
        b_tmp = signal.firwin(int(N), 0.5 * (fp + fr), window=("kaiser", beta_k), fs=FS)
        y_tmp = signal.lfilter(b_tmp, [1.0], v)
        _, c_ok, b_dec = demodula(y_tmp, (int(N) - 1) // 2)
        bers_fir.append(np.mean(b_dec != bits_ref))
        crcs_fir.append(all(c_ok))

    min_n_fir = int(min(N for N, ok in zip(ns_fir, crcs_fir) if ok))
    falha_n_fir = int(max(N for N, ok in zip(ns_fir, crcs_fir) if not ok))

    # (b) Varredura de ordem para o filtro IIR Elíptico
    ordens_iir = np.arange(ord_iir_ref, 0, -1)
    bers_iir = []
    crcs_iir = []
    for ordem in ordens_iir:
        sos_tmp = signal.ellip(int(ordem), ap, ar, fp / nyq, btype="low", output="sos")
        y_tmp = signal.sosfilt(sos_tmp, v)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gd_tmp = np.zeros_like(w)
            for sec in sos_tmp:
                _, gd_sec = signal.group_delay((sec[:3], sec[3:]), w=w, fs=FS)
                gd_tmp += gd_sec
        atraso_tmp = int(round(np.mean(gd_tmp[w <= BW_PLANA])))
        _, c_ok, b_dec = demodula(y_tmp, atraso_tmp)
        bers_iir.append(np.mean(b_dec != bits_ref))
        crcs_iir.append(all(c_ok))

    min_ord_iir = int(min(o for o, ok in zip(ordens_iir, crcs_iir) if ok))
    falha_ord_iir = int(max(o for o, ok in zip(ordens_iir, crcs_iir) if not ok))

    print("\n[ETAPA 6] Estudo de Ordem:")
    print(f"  FIR Kaiser:   menor N válido = {min_n_fir} | ponto de falha = {falha_n_fir}")
    print(f"  IIR Elíptico: menor ordem válida = {min_ord_iir} | ponto de falha = {falha_ord_iir}")

    fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(11, 4.3))

    ax6a.plot(ns_fir, bers_fir, color="#1f77b4", lw=1.5)
    ax6a.axvline(min_n_fir, color="green", ls="--", lw=1.2, label=f"Menor N válido (N = {min_n_fir})")
    ax6a.axvline(falha_n_fir, color="red", ls=":", lw=1.2, label=f"Ponto de falha (N = {falha_n_fir})")
    ax6a.set_title("Grupo G22 — Etapa 6: BER vs. Comprimento N (FIR)")
    ax6a.set_xlabel("Número de coeficientes N")
    ax6a.set_ylabel("Taxa de Erro de Bit (BER)")
    ax6a.grid(True, alpha=0.3)
    ax6a.legend(loc="upper right")

    ax6b.plot(ordens_iir, bers_iir, "o-", color="#ff7f0e", lw=1.6, markersize=6)
    ax6b.axvline(min_ord_iir, color="green", ls="--", lw=1.2, label=f"Menor ordem válida (ordem = {min_ord_iir})")
    ax6b.axvline(falha_ord_iir, color="red", ls=":", lw=1.2, label=f"Ponto de falha (ordem = {falha_ord_iir})")
    ax6b.set_title("Grupo G22 — Etapa 6: BER vs. Ordem (IIR Elíptico)")
    ax6b.set_xlabel("Ordem do filtro IIR")
    ax6b.set_ylabel("Taxa de Erro de Bit (BER)")
    ax6b.set_xticks(ordens_iir)
    ax6b.grid(True, alpha=0.3)
    ax6b.legend(loc="upper right")

    fig6.tight_layout()
    fig6.savefig(os.path.join(pasta_figuras, "etapa6_estudo_ordem.png"), dpi=300)
    plt.show()

    # =========================================================================
    # ETAPA 7: RESUMO COMPARATIVO
    # =========================================================================
    mult_fir = n_taps_ref
    mult_iir = 5 * sos_iir.shape[0]
    print("\n[ETAPA 7] Comparação FIR vs. IIR:")
    print(f"  Multiplicações/amostra: FIR = {mult_fir} | IIR = {mult_iir}")
    print(f"  Atraso (amostras):      FIR = {atraso_fir} | IIR = {atraso_iir}")
    print(f"  Margem até falha:       FIR = +{n_taps_ref - falha_n_fir} taps | IIR = +{ord_iir_ref - falha_ord_iir} ordens")


if __name__ == "__main__":
    r, v, fc, phi, filtros = executar_etapas_1_a_4()
    executar_etapas_5_a_7(r, v, filtros)
