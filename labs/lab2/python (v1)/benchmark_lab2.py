#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Комплекс верификации, профилирования и тестирования масштабируемости
для Лабораторной работы №2.

Поддерживает:
  - локальный запуск через mpiexec или mpirun;
  - кластерный запуск через srun;
  - перерисовку графиков по готовым CSV (--plot-only).
"""

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SOLVER_PATH = os.path.join(SCRIPT_DIR, "hyperbolic.py")


def detect_runner(preferred="auto"):
    """Находит установленную в системе программу запуска MPI (`srun`, `mpirun` или `mpiexec`)."""
    if preferred != "auto":
        return preferred
    if shutil.which("srun"):
        return "srun"
    if shutil.which("mpirun"):
        return "mpirun"
    if shutil.which("mpiexec"):
        return "mpiexec"
    if os.name == "nt":
        msmpi = r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe"
        conda_mpi = os.path.join(os.path.dirname(sys.executable), "Library", "bin", "mpiexec.exe")
        for cand in (conda_mpi, msmpi):
            if os.path.isfile(cand):
                return cand
    raise RuntimeError("Не найден MPI-запускатор (srun / mpirun / mpiexec). Укажите через --runner.")


def build_mpi_command(runner, python_exe, procs, script_args,
                      partition=None, nodelist=None, exclude=None, ntasks_per_node=None,
                      extra_mpi_args=None, script_path=SOLVER_PATH):
    """Собирает готовую команду запуска Python-скрипта через `srun`, `mpirun` или `mpiexec`."""
    runner_name = os.path.basename(runner).lower()
    if procs == 1 and "srun" not in runner_name:
        cmd = [python_exe, script_path] + script_args
        return cmd

    if "srun" in runner_name:
        cmd = [runner, "-n", str(procs)]
        if partition:
            cmd += ["-p", partition]
        if exclude:
            cmd += ["-x", exclude]
        nodes_needed = 1 if procs == 1 else (math.ceil(procs / ntasks_per_node) if ntasks_per_node else None)
        if nodelist:
            if "," in nodelist and "[" not in nodelist and nodes_needed is not None:
                nodes_arr = [n.strip() for n in nodelist.split(",") if n.strip()]
                selected = nodes_arr[:min(len(nodes_arr), nodes_needed)]
                cmd += ["-w", ",".join(selected)]
                if len(selected) == nodes_needed:
                    cmd += [f"--nodes={nodes_needed}"]
            else:
                cmd += ["-w", nodelist]
        elif nodes_needed is not None:
            cmd += [f"--nodes={nodes_needed}"]

        if procs == 1:
            cmd += ["--ntasks-per-node=1"]
        elif ntasks_per_node:
            cmd += [f"--ntasks-per-node={min(procs, ntasks_per_node)}"]
        if extra_mpi_args:
            cmd += extra_mpi_args
        cmd += [python_exe, script_path] + script_args
        return cmd

    # mpirun / mpiexec
    cmd = [runner, "-n", str(procs)]
    if extra_mpi_args:
        cmd += extra_mpi_args
    cmd += [python_exe, script_path] + script_args
    return cmd


def run_solver_once(runner, python_exe, procs, nx, ny, m_steps, t_end,
                    b_halo=1, px=None, py=None, comm_mode="auto",
                    kernel="auto", balance="uniform", save_npz=None,
                    partition=None, nodelist=None, exclude=None, ntasks_per_node=None,
                    extra_mpi_args=None):
    """Один раз запускает решатель `hyperbolic.py` в 1 поток BLAS и возвращает результат из JSON."""
    script_args = [
        "-Nx", str(nx), "-Ny", str(ny), "-M", str(m_steps), "-T", str(t_end),
        "-B", str(b_halo), "--comm-mode", comm_mode, "--kernel", kernel,
        "--balance", balance, "--json",
    ]
    if px is not None:
        script_args += ["-Px", str(px)]
    if py is not None:
        script_args += ["-Py", str(py)]
    if save_npz is not None:
        script_args += ["--save", "--output", save_npz]

    cmd = build_mpi_command(
        runner, python_exe, procs, script_args,
        partition=partition, nodelist=nodelist, exclude=exclude,
        ntasks_per_node=ntasks_per_node, extra_mpi_args=extra_mpi_args,
    )

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")

    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise RuntimeError(
            f"Ошибка запуска ({res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )

    for line in reversed(res.stdout.strip().splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)

    raise RuntimeError(f"Не найден JSON-вывод в stdout команды {' '.join(cmd)}:\n{res.stdout}")


def run_measured(runner, python_exe, procs, nx, ny, m_steps, t_end, repeats=3, **kwargs):
    """Запускает решатель `repeats` раз подряд и берёт лучшее и среднее (медианное) время."""
    runs = []
    for _ in range(repeats):
        runs.append(run_solver_once(runner, python_exe, procs, nx, ny, m_steps, t_end, **kwargs))

    tot_vals = [r["time_tot"] for r in runs]
    sol_vals = [r["time_sol"] for r in runs]
    best = dict(runs[0])
    best["time_tot_min"] = float(np.min(tot_vals))
    best["time_tot_med"] = float(np.median(tot_vals))
    best["time_sol_min"] = float(np.min(sol_vals))
    best["time_sol_med"] = float(np.median(sol_vals))
    best["repeats"] = repeats
    return best


def save_csv(path, rows):
    """Сохраняет список словарей с результатами замеров в CSV-таблицу."""
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path):
    """Читает сохранённую CSV-таблицу обратно в список словарей (или пустой список, если файла нет)."""
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Наборы экспериментов
# ---------------------------------------------------------------------------

def suite_verify(args, runner, out_dir):
    """Сверяет решения при разных настройках MPI между собой (относительно P=1) и с точным ответом."""
    print("\n[1/4] Верификация численной точности (сверка с P=1 и аналитическим решением)...")
    rows = []
    with tempfile.TemporaryDirectory() as tmpdir:
        test_grids = [
            (100, 100, 1000, 5.0),
            (107, 73, 403, 2.5),
        ]
        for nx, ny, m_steps, t_end in test_grids:
            ref_npz = os.path.join(tmpdir, f"ref_{nx}_{ny}_{m_steps}.npz")
            run_solver_once(
                runner, args.python, 1, nx, ny, m_steps, t_end,
                b_halo=1, comm_mode="auto", kernel="slice", balance="uniform",
                save_npz=ref_npz, partition=args.partition,
                nodelist=args.nodelist, exclude=args.exclude, ntasks_per_node=1,
            )
            u_ref = np.load(ref_npz)["u"]

            configs = [
                (1, 1, None, None, "auto", "auto", "uniform"),
                (2, 1, None, None, "overlap", "slice", "uniform"),
                (4, 1, 2, 2, "sendrecv", "slice", "uniform"),
                (4, 1, 2, 2, "persistent", "inplace", "uniform"),
                (4, 1, 2, 2, "overlap", "auto", "uniform"),
                (4, 3, 2, 2, "persistent", "auto", "uniform"),
                (6, 4, 3, 2, "persistent", "auto", "uniform"),
                (4, 2, None, None, "persistent", "auto", "auto"),
            ]
            max_p = max(args.procs)
            for p, b, px, py, cm, kn, bal in configs:
                if p > max_p:
                    continue
                out_npz = os.path.join(tmpdir, "out.npz")
                res = run_solver_once(
                    runner, args.python, p, nx, ny, m_steps, t_end,
                    b_halo=b, px=px, py=py, comm_mode=cm, kernel=kn, balance=bal,
                    save_npz=out_npz, partition=args.partition,
                    nodelist=args.nodelist, exclude=args.exclude,
                    ntasks_per_node=args.ntasks_per_node,
                )
                u_got = np.load(out_npz)["u"]
                diff = float(np.max(np.abs(u_got - u_ref)))
                passed = (diff < 1e-12) and (res["error"] < 0.02)
                row = {
                    "Nx": nx, "Ny": ny, "M": m_steps, "P": p,
                    "Px": res["Px"], "Py": res["Py"], "B": res["B"],
                    "comm_mode": res["comm_mode"], "kernel": res["kernel"],
                    "balance": bal, "error_vs_exact": f"{res['error']:.6e}",
                    "max_diff_vs_seq": f"{diff:.3e}", "passed": passed,
                }
                rows.append(row)
                status = "OK" if passed else "FAIL"
                print(
                    f"  [{status}] {nx}x{ny} M={m_steps} P={p} ({res['Px']}x{res['Py']}) "
                    f"B={res['B']} {res['comm_mode']}/{res['kernel']} diff={diff:.3e} err={res['error']:.3e}"
                )
                if not passed:
                    raise AssertionError(f"Верификация не пройдена: diff={diff}, error={res['error']}")

    save_csv(os.path.join(out_dir, "verify_results.csv"), rows)
    return rows


def suite_scaling(args, runner, out_dir):
    """Измеряет время, ускорение и эффективность распараллеливания при росте числа процессов `P`."""
    nx, ny, m_steps, t_end = args.nx, args.ny, args.m_steps, args.t_end
    print(f"\n[2/4] Сильная масштабируемость (Strong Scaling): {nx}x{ny}, M={m_steps}, T={t_end}...")

    base = None
    if 1 not in args.procs:
        base = run_measured(
            runner, args.python, 1, nx, ny, m_steps, t_end, repeats=args.repeats,
            b_halo=1, comm_mode="auto", kernel=args.kernel, balance="uniform",
            partition=args.partition, nodelist=args.nodelist, exclude=args.exclude, ntasks_per_node=1,
        )

    raw_results = []
    for p in args.procs:
        b_val = 0 if p == 1 else args.b_halo
        res = run_measured(
            runner, args.python, p, nx, ny, m_steps, t_end, repeats=args.repeats,
            b_halo=b_val if p > 1 else 1, comm_mode=args.comm_mode,
            kernel=args.kernel, balance=args.balance,
            partition=args.partition, nodelist=args.nodelist, exclude=args.exclude,
            ntasks_per_node=1 if p == 1 else args.ntasks_per_node,
        )
        raw_results.append((p, res))
        if p == 1:
            base = res

    t1_tot = base["time_tot_min"]
    t1_sol = base["time_sol_min"]

    rows = []
    for p, res in raw_results:
        s_tot = t1_tot / res["time_tot_min"]
        s_sol = t1_sol / res["time_sol_min"]
        e_tot = (s_tot / p) * 100.0
        e_sol = (s_sol / p) * 100.0
        row = {
            "Nx": nx, "Ny": ny, "M": m_steps, "T": t_end,
            "P": p, "Px": res["Px"], "Py": res["Py"], "B": res["B"],
            "comm_mode": res["comm_mode"], "kernel": res["kernel"],
            "time_tot_min": f"{res['time_tot_min']:.6f}",
            "time_tot_med": f"{res['time_tot_med']:.6f}",
            "time_sol_min": f"{res['time_sol_min']:.6f}",
            "time_sol_med": f"{res['time_sol_med']:.6f}",
            "speedup_tot": f"{s_tot:.4f}",
            "speedup_sol": f"{s_sol:.4f}",
            "eff_tot_pct": f"{e_tot:.2f}",
            "eff_sol_pct": f"{e_sol:.2f}",
            "error": f"{res['error']:.6e}",
            "hosts": "|".join(res["hosts"]),
        }
        rows.append(row)
        print(
            f"  P={p:2d} ({res['Px']:2d}x{res['Py']:2d}, B={res['B']}, {res['comm_mode']:10s}, {res['kernel']:7s}) | "
            f"T_sol={res['time_sol_min']:.4f}s | S_sol={s_sol:.2f}x | E_sol={e_sol:6.2f}% | E_tot={e_tot:6.2f}%"
        )

    save_csv(os.path.join(out_dir, "scaling_results.csv"), rows)
    return rows, t1_sol


def suite_ablation(args, runner, out_dir, t1_sol=None):
    """Сравнивает разные способы разбиения и пересылки (1D/2D, способы обмена и толщину границ `B`)."""
    nx, ny, m_steps, t_end = args.nx, args.ny, args.m_steps, args.t_end
    p_target = max(p for p in args.procs if p >= 2) if any(p >= 2 for p in args.procs) else 4
    print(f"\n[3/4] Абляционный анализ методов параллелизации при P={p_target} ({nx}x{ny}, M={m_steps})...")

    if t1_sol is None:
        base = run_measured(
            runner, args.python, 1, nx, ny, m_steps, t_end, repeats=args.repeats,
            kernel=args.kernel, partition=args.partition, nodelist=args.nodelist, exclude=args.exclude, ntasks_per_node=1,
        )
        t1_sol = base["time_sol_min"]

    # Набор конфигураций: 1D vs 2D, sendrecv vs persistent vs overlap, B=1..4
    px_2d, py_2d = None, None
    # Находим максимально квадратное 2D-разбиение для наглядного сравнения с 1D
    best_pair = (p_target, 1)
    for d in range(1, int(math.sqrt(p_target)) + 1):
        if p_target % d == 0:
            best_pair = (p_target // d, d)
    px_2d, py_2d = best_pair

    variants = [
        ("1D_sendrecv_B1", p_target, 1, 1, "sendrecv"),
        ("1D_persistent_B1", p_target, 1, 1, "persistent"),
        ("2D_sendrecv_B1", px_2d, py_2d, 1, "sendrecv"),
        ("2D_persistent_B1", px_2d, py_2d, 1, "persistent"),
        ("2D_overlap_B1", px_2d, py_2d, 1, "overlap"),
        ("2D_persistent_B2", px_2d, py_2d, 2, "persistent"),
        ("2D_persistent_B3", px_2d, py_2d, 3, "persistent"),
        ("2D_persistent_B4", px_2d, py_2d, 4, "persistent"),
    ]

    rows = []
    for label, px, py, b_val, cm in variants:
        if (px == 1 and py == 1) or px == p_target and py == 1 and p_target == 2 and label.startswith("2D"):
            pass
        res = run_measured(
            runner, args.python, p_target, nx, ny, m_steps, t_end, repeats=args.repeats,
            b_halo=b_val, px=px, py=py, comm_mode=cm, kernel=args.kernel,
            balance=args.balance, partition=args.partition, nodelist=args.nodelist, exclude=args.exclude,
            ntasks_per_node=args.ntasks_per_node,
        )
        s_sol = t1_sol / res["time_sol_min"]
        e_sol = (s_sol / p_target) * 100.0
        row = {
            "variant": label, "P": p_target, "Px": res["Px"], "Py": res["Py"],
            "B": res["B"], "comm_mode": res["comm_mode"], "kernel": res["kernel"],
            "time_sol_min": f"{res['time_sol_min']:.6f}",
            "time_tot_min": f"{res['time_tot_min']:.6f}",
            "speedup_sol": f"{s_sol:.4f}",
            "eff_sol_pct": f"{e_sol:.2f}",
        }
        rows.append(row)
        print(
            f"  {label:18s} ({res['Px']}x{res['Py']}, B={res['B']}) | "
            f"T_sol={res['time_sol_min']:.4f}s | S={s_sol:.2f}x | E={e_sol:.2f}%"
        )

    save_csv(os.path.join(out_dir, "ablation_results.csv"), rows)
    return rows


def suite_crossover(args, runner, out_dir):
    """Проверяет, начиная с какого размера сетки `N` параллельный расчёт выходит на эффективность выше 80%."""
    print("\n[4/4] Зависимость эффективности от размера сетки Nx=Ny (порог окупаемости >80%)...")
    p_target = max(p for p in args.procs if p >= 2) if any(p >= 2 for p in args.procs) else 4

    # Шаг M подбирается пропорционально N так, чтобы CFL^2 <= 0.72 при T=0.4
    t_end = 0.4
    grid_sizes = args.crossover_sizes
    rows = []

    for n in grid_sizes:
        m_steps = max(200, int(math.ceil(n * t_end * 1.7)))
        r1 = run_measured(
            runner, args.python, 1, n, n, m_steps, t_end, repeats=max(2, args.repeats - 1),
            kernel=args.kernel, partition=args.partition, nodelist=args.nodelist, exclude=args.exclude, ntasks_per_node=1,
        )
        rp = run_measured(
            runner, args.python, p_target, n, n, m_steps, t_end, repeats=max(2, args.repeats - 1),
            b_halo=args.b_halo, comm_mode=args.comm_mode, kernel=args.kernel, balance=args.balance,
            partition=args.partition, nodelist=args.nodelist, exclude=args.exclude, ntasks_per_node=args.ntasks_per_node,
        )
        s_sol = r1["time_sol_min"] / rp["time_sol_min"]
        e_sol = (s_sol / p_target) * 100.0
        s_tot = r1["time_tot_min"] / rp["time_tot_min"]
        e_tot = (s_tot / p_target) * 100.0
        row = {
            "N": n, "M": m_steps, "T": t_end, "P": p_target,
            "Px": rp["Px"], "Py": rp["Py"], "B": rp["B"],
            "T1_sol": f"{r1['time_sol_min']:.6f}",
            "TP_sol": f"{rp['time_sol_min']:.6f}",
            "speedup_sol": f"{s_sol:.4f}",
            "eff_sol_pct": f"{e_sol:.2f}",
            "eff_tot_pct": f"{e_tot:.2f}",
        }
        rows.append(row)
        print(
            f"  N={n:4d} (M={m_steps:4d}) | T1={r1['time_sol_min']:.4f}s | "
            f"T{p_target}={rp['time_sol_min']:.4f}s | S={s_sol:.2f}x | E_sol={e_sol:6.2f}%"
        )

    save_csv(os.path.join(out_dir, "grid_size_crossover.csv"), rows)
    return rows


# ---------------------------------------------------------------------------
# Построение графиков
# ---------------------------------------------------------------------------

def generate_plots(out_dir):
    """Рисует по готовым CSV-таблицам 3 графика в PNG: масштабируемость, сравнение методов и рост сетки."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Предупреждение: не удалось импортировать matplotlib ({exc}), графики пропущены.")
        return

    plt.rcParams.update({
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "figure.dpi": 150,
    })

    # 1. Масштабируемость: время, ускорение и эффективность
    scaling = load_csv(os.path.join(out_dir, "scaling_results.csv"))
    if scaling:
        ps = [int(r["P"]) for r in scaling]
        t_sol = [float(r["time_sol_min"]) for r in scaling]
        s_sol = [float(r["speedup_sol"]) for r in scaling]
        e_sol = [float(r["eff_sol_pct"]) for r in scaling]
        e_tot = [float(r["eff_tot_pct"]) for r in scaling]
        nx, ny, m = scaling[0]["Nx"], scaling[0]["Ny"], scaling[0]["M"]

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

        axes[0].plot(ps, t_sol, "o-", lw=2, color="#1f77b4", label="MPI solver (time_sol)")
        axes[0].set_xlabel("Число процессов P")
        axes[0].set_ylabel("Время расчёта, с")
        axes[0].set_title(f"Время выполнения ({nx}x{ny}, M={m})")
        axes[0].set_xticks(ps)
        axes[0].legend()

        axes[1].plot(ps, ps, "--", color="gray", label="Идеальное ускорение (S=P)")
        axes[1].plot(ps, s_sol, "o-", lw=2, color="#2ca02c", label="Фактическое ускорение")
        axes[1].set_xlabel("Число процессов P")
        axes[1].set_ylabel("Ускорение S = T1 / TP")
        axes[1].set_title("Ускорение расчёта")
        axes[1].set_xticks(ps)
        axes[1].legend()

        axes[2].axhline(80.0, color="#d62728", ls="--", lw=1.8, label="Порог 80%")
        axes[2].plot(ps, e_sol, "o-", lw=2, color="#1f77b4", label="Эффективность (time_sol)")
        axes[2].plot(ps, e_tot, "s--", lw=1.5, color="#ff7f0e", label="Эффективность (time_tot)")
        axes[2].set_xlabel("Число процессов P")
        axes[2].set_ylabel("Эффективность E, %")
        axes[2].set_ylim(0, max(115.0, max(e_sol) + 10))
        axes[2].set_title("Параллельная эффективность")
        axes[2].set_xticks(ps)
        axes[2].legend()

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "01_scaling_speedup_efficiency.png"))
        plt.close(fig)

    # 2. Абляционный анализ методов обмена и B
    ablation = load_csv(os.path.join(out_dir, "ablation_results.csv"))
    if ablation:
        labels = [r["variant"] for r in ablation]
        effs = [float(r["eff_sol_pct"]) for r in ablation]
        times = [float(r["time_sol_min"]) for r in ablation]
        p_val = ablation[0]["P"]

        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        y_pos = np.arange(len(labels))

        axes[0].barh(y_pos, times, color="#4c72b0")
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels(labels)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Время расчёта time_sol, с")
        axes[0].set_title(f"Сравнение реализаций MPI при P={p_val}")

        colors = ["#2ca02c" if e >= 80.0 else "#dd8452" for e in effs]
        axes[1].barh(y_pos, effs, color=colors)
        axes[1].axvline(80.0, color="#d62728", ls="--", lw=1.8, label="Порог 80%")
        axes[1].set_xlim(0, max(105.0, max(effs) + 10))
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(labels)
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Эффективность E, %")
        axes[1].set_title(f"Параллельная эффективность вариантов (P={p_val})")
        axes[1].legend(loc="lower right")

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "02_ablation_comm_and_b.png"))
        plt.close(fig)

    # 3. Зависимость эффективности от размера сетки
    crossover = load_csv(os.path.join(out_dir, "grid_size_crossover.csv"))
    if crossover:
        ns = [int(r["N"]) for r in crossover]
        e_sol = [float(r["eff_sol_pct"]) for r in crossover]
        e_tot = [float(r["eff_tot_pct"]) for r in crossover]
        p_val = crossover[0]["P"]

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.axhline(80.0, color="#d62728", ls="--", lw=1.8, label="Порог 80%")
        ax.plot(ns, e_sol, "o-", lw=2, color="#1f77b4", label=f"E_sol (P={p_val})")
        ax.plot(ns, e_tot, "s--", lw=1.5, color="#ff7f0e", label=f"E_tot (P={p_val})")
        ax.set_xlabel("Размер сетки N = Nx = Ny")
        ax.set_ylabel("Эффективность E, %")
        ax.set_ylim(0, max(115.0, max(e_sol) + 10))
        ax.set_title(f"Влияние размера задачи N на эффективность при P={p_val}")
        ax.legend()

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "03_grid_size_crossover.png"))
        plt.close(fig)


def parse_args():
    """Читает аргументы командной строки для настройки серии замеров и выбора запускатора."""
    parser = argparse.ArgumentParser(
        description="Бенчмарк и верификация Лабораторной работы №2 (2D wave MPI)."
    )
    parser.add_argument("--python", default=sys.executable, help="Путь к интерпретатору Python.")
    parser.add_argument("--runner", default="auto", help="Запускатор MPI: auto, srun, mpirun, mpiexec.")
    parser.add_argument("--partition", default=None, help="Раздел SLURM (-p), например all.")
    parser.add_argument("--nodelist", default=None, help="Список узлов SLURM (-w), например opi1,opi2,opi3,opi4,opi5,opi6.")
    parser.add_argument("--exclude", default=None, help="Исключённые узлы SLURM (-x), например mpi,rpi1,rpi2,rpi3,rpi4.")
    parser.add_argument("--ntasks-per-node", type=int, default=None, help="Процессов на узел (--ntasks-per-node).")
    parser.add_argument("--procs", type=int, nargs="+", default=[1, 2, 4, 8], help="Список значений P для замеров.")
    parser.add_argument("-Nx", dest="nx", type=int, default=1200, help="Размер сетки Nx.")
    parser.add_argument("-Ny", dest="ny", type=int, default=1200, help="Размер сетки Ny.")
    parser.add_argument("-M", dest="m_steps", type=int, default=1200, help="Число шагов M.")
    parser.add_argument("-T", dest="t_end", type=float, default=0.6, help="Конечное время T.")
    parser.add_argument("-B", dest="b_halo", type=int, default=1, help="Толщина гало-слоя B.")
    parser.add_argument("--comm-mode", default="auto", choices=["auto", "overlap", "persistent", "sendrecv"])
    parser.add_argument("--kernel", default="auto", choices=["auto", "inplace", "slice"])
    parser.add_argument("--balance", default="uniform", choices=["uniform", "auto"])
    parser.add_argument("--repeats", type=int, default=3, help="Число повторов на конфигурацию.")
    parser.add_argument("--crossover-sizes", type=int, nargs="+", default=[100, 200, 400, 800, 1200])
    parser.add_argument("--output-dir", default=os.path.join(SCRIPT_DIR, "results"), help="Директория результатов.")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-crossover", action="store_true")
    parser.add_argument("--plot-only", action="store_true", help="Перерисовать графики по CSV без запусков.")
    return parser.parse_args()


def main():
    """Запускает выбранные серии проверок и замеров, сохраняет таблицы и строит графики."""
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    if args.plot_only:
        generate_plots(args.output_dir)
        print(f"Графики обновлены в '{args.output_dir}'.")
        return

    runner = detect_runner(args.runner)
    print(f"Используется MPI runner: {runner}")
    print(f"Python: {args.python}")
    print(f"Результаты будут сохранены в: {args.output_dir}")

    if not args.skip_verify:
        suite_verify(args, runner, args.output_dir)
    _, t1_sol = suite_scaling(args, runner, args.output_dir)
    if not args.skip_ablation:
        suite_ablation(args, runner, args.output_dir, t1_sol=t1_sol)
    if not args.skip_crossover:
        suite_crossover(args, runner, args.output_dir)

    generate_plots(args.output_dir)
    print(f"\nГотово! CSV и графики сохранены в '{args.output_dir}'.")


if __name__ == "__main__":
    main()
