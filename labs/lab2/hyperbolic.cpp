// Параллельное решение двумерного ДУЧП гиперболического типа
// с использованием явной разностной схемы 2-го порядка

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void split_axis(int total, int procs, int coord, int& count, int& displ) {
    int base = total / procs;
    int rem = total % procs;
    count = base + (coord < rem ? 1 : 0);
    displ = coord * base + std::min(coord, rem);
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    double start_time1 = MPI_Wtime();

    int P = 1, rank_world = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_world);


    int Nx = 100, Ny = 100, M = 1000;
    double T = 5.0;
    int Px = 0, Py = 0;
    bool noheader = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-Nx" && i + 1 < argc) Nx = std::atoi(argv[++i]);
        else if (arg == "-Ny" && i + 1 < argc) Ny = std::atoi(argv[++i]);
        else if (arg == "-M" && i + 1 < argc) M = std::atoi(argv[++i]);
        else if (arg == "-T" && i + 1 < argc) T = std::atof(argv[++i]);
        else if (arg == "-Px" && i + 1 < argc) Px = std::atoi(argv[++i]);
        else if (arg == "-Py" && i + 1 < argc) Py = std::atoi(argv[++i]);
        else if (arg == "--noheader") noheader = true;
    }

    const double c = 1.0;
    const double xmin = 0.0, xmax = 1.0;
    const double ymin = 0.0, ymax = 1.0;
    const double t0 = 0.0;

    const double dx = (xmax - xmin) / Nx;
    const double dy = (ymax - ymin) / Ny;
    const double dt = (T - t0) / M;

    const double cx = (c * dt / dx) * (c * dt / dx);
    const double cy = (c * dt / dy) * (c * dt / dy);
    const double c0 = 2.0 - 2.0 * cx - 2.0 * cy;

    if (rank_world == 0 && (cx + cy) > 1.0) {
        std::cerr << "WARNING: Нарушено условие устойчивости: cx + cy = "
                  << (cx + cy) << " > 1.0\n";
    }

    const double kx = 2.0 * M_PI / xmax;
    const double ky = 3.0 * M_PI / ymax;
    const double omega = c * std::sqrt(kx * kx + ky * ky);

    if (Px == 0 && Py == 0) {
        int dims[2] = {0, 0};
        MPI_Dims_create(P, 2, dims);
        Px = dims[0];
        Py = dims[1];
    } else if (Px > 0 && Py == 0) {
        Py = P / Px;
    } else if (Py > 0 && Px == 0) {
        Px = P / Py;
    }

    MPI_Comm cart = MPI_COMM_WORLD;
    int rank = 0, rank_x = 0, rank_y = 0;
    int left_rank = MPI_PROC_NULL, right_rank = MPI_PROC_NULL;
    int bot_rank = MPI_PROC_NULL, top_rank = MPI_PROC_NULL;

    if (P > 1) {
        int dims[2] = {Py, Px};
        int periods[2] = {0, 0};
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart);
        MPI_Comm_rank(cart, &rank);
        int coords[2] = {0, 0};
        MPI_Cart_coords(cart, rank, 2, coords);
        rank_y = coords[0];
        rank_x = coords[1];
        MPI_Cart_shift(cart, 0, 1, &bot_rank, &top_rank);
        MPI_Cart_shift(cart, 1, 1, &left_rank, &right_rank);
    }

    int nx_part = 0, displ_x = 0;
    int ny_part = 0, displ_y = 0;
    split_axis(Nx + 1, Px, rank_x, nx_part, displ_x);
    split_axis(Ny + 1, Py, rank_y, ny_part, displ_y);

    const int B = (P == 1) ? 0 : 1;
    const int halo_left  = (rank_x > 0) ? 1 : 0;
    const int halo_right = (rank_x < Px - 1) ? 1 : 0;
    const int halo_bot   = (rank_y > 0) ? 1 : 0;
    const int halo_top   = (rank_y < Py - 1) ? 1 : 0;

    const int i_own_start = halo_left;
    const int j_own_start = halo_bot;
    const int nx_aux = halo_left + nx_part + halo_right;
    const int ny_aux = halo_bot + ny_part + halo_top;

    const size_t layer_size = static_cast<size_t>(nx_aux) * ny_aux;
    std::vector<double> u0(layer_size, 0.0);
    std::vector<double> u1(layer_size, 0.0);
    std::vector<double> u2(layer_size, 0.0);
    double* slots[3] = {u0.data(), u1.data(), u2.data()};

    std::vector<double> send_bot(nx_part), recv_bot(nx_part);
    std::vector<double> send_top(nx_part), recv_top(nx_part);

    std::vector<MPI_Request> reqs[3];
    if (P > 1) {
        for (int s = 0; s < 3; ++s) {
            MPI_Request req;
            if (left_rank != MPI_PROC_NULL) {
                MPI_Send_init(&slots[s][i_own_start * ny_aux + j_own_start], ny_part,
                              MPI_DOUBLE, left_rank, 100, cart, &req);
                reqs[s].push_back(req);
                MPI_Recv_init(&slots[s][0 * ny_aux + j_own_start], ny_part,
                              MPI_DOUBLE, left_rank, 101, cart, &req);
                reqs[s].push_back(req);
            }
            if (right_rank != MPI_PROC_NULL) {
                MPI_Send_init(&slots[s][(i_own_start + nx_part - 1) * ny_aux + j_own_start], ny_part,
                              MPI_DOUBLE, right_rank, 101, cart, &req);
                reqs[s].push_back(req);
                MPI_Recv_init(&slots[s][(i_own_start + nx_part) * ny_aux + j_own_start], ny_part,
                              MPI_DOUBLE, right_rank, 100, cart, &req);
                reqs[s].push_back(req);
            }
            if (bot_rank != MPI_PROC_NULL) {
                MPI_Send_init(send_bot.data(), nx_part, MPI_DOUBLE, bot_rank, 102, cart, &req);
                reqs[s].push_back(req);
                MPI_Recv_init(recv_bot.data(), nx_part, MPI_DOUBLE, bot_rank, 103, cart, &req);
                reqs[s].push_back(req);
            }
            if (top_rank != MPI_PROC_NULL) {
                MPI_Send_init(send_top.data(), nx_part, MPI_DOUBLE, top_rank, 103, cart, &req);
                reqs[s].push_back(req);
                MPI_Recv_init(recv_top.data(), nx_part, MPI_DOUBLE, top_rank, 102, cart, &req);
                reqs[s].push_back(req);
            }
        }
    }

    auto exchange_halos = [&](int s) {
        if (P == 1 || reqs[s].empty()) return;
        double* layer = slots[s];
        if (bot_rank != MPI_PROC_NULL) {
            for (int i = 0; i < nx_part; ++i)
                send_bot[i] = layer[(i_own_start + i) * ny_aux + j_own_start];
        }
        if (top_rank != MPI_PROC_NULL) {
            for (int i = 0; i < nx_part; ++i)
                send_top[i] = layer[(i_own_start + i) * ny_aux + (j_own_start + ny_part - 1)];
        }
        MPI_Startall(static_cast<int>(reqs[s].size()), reqs[s].data());
        MPI_Waitall(static_cast<int>(reqs[s].size()), reqs[s].data(), MPI_STATUSES_IGNORE);
        if (bot_rank != MPI_PROC_NULL) {
            for (int i = 0; i < nx_part; ++i)
                layer[(i_own_start + i) * ny_aux + 0] = recv_bot[i];
        }
        if (top_rank != MPI_PROC_NULL) {
            for (int i = 0; i < nx_part; ++i)
                layer[(i_own_start + i) * ny_aux + (j_own_start + ny_part)] = recv_top[i];
        }
    };

    if (P > 1) MPI_Barrier(cart);
    double start_time2 = MPI_Wtime();

    if (M >= 1) {
        const int gx0 = displ_x - halo_left;
        const int gy0 = displ_y - halo_bot;
        for (int i = 1; i < nx_aux - 1; ++i) {
            const double x_val = xmin + (gx0 + i) * dx;
            const double sx = std::sin(kx * x_val);
            double* row_u1 = &slots[1][i * ny_aux];
            for (int j = 1; j < ny_aux - 1; ++j) {
                const double y_val = ymin + (gy0 + j) * dy;
                row_u1[j] = dt * omega * sx * std::sin(ky * y_val);
            }
        }
        if (M > 1) exchange_halos(1);
    }

    int sp = 0, sc = (M >= 1 ? 1 : 0), sn = 2;
    for (int m = 1; m < M; ++m) {
        const double* up = slots[sp];
        const double* uc = slots[sc];
        double* un = slots[sn];

        for (int i = 1; i < nx_aux - 1; ++i) {
            const int off = i * ny_aux;
            for (int j = 1; j < ny_aux - 1; ++j) {
                const int k = off + j;
                un[k] = c0 * uc[k] - up[k]
                      + cx * (uc[k + ny_aux] + uc[k - ny_aux])
                      + cy * (uc[k + 1] + uc[k - 1]);
            }
        }

        if (m < M - 1) exchange_halos(sn);

        int tmp_s = sp;
        sp = sc;
        sc = sn;
        sn = tmp_s;
    }

    std::vector<double> u_owned(static_cast<size_t>(nx_part) * ny_part);
    const double* final_layer = slots[sc];
    for (int i = 0; i < nx_part; ++i) {
        std::copy_n(&final_layer[(i_own_start + i) * ny_aux + j_own_start],
                    ny_part, &u_owned[static_cast<size_t>(i) * ny_part]);
    }

    std::vector<double> u_T;
    if (P == 1) {
        u_T = std::move(u_owned);
    } else {
        std::vector<int> counts, displs;
        std::vector<int> rx_list, ry_list, nx_list, ny_list, dx_list, dy_list;
        std::vector<double> flat_recv;

        if (rank == 0) {
            counts.resize(P);
            displs.resize(P);
            rx_list.resize(P);
            ry_list.resize(P);
            nx_list.resize(P);
            ny_list.resize(P);
            dx_list.resize(P);
            dy_list.resize(P);
            int offset = 0;
            for (int r = 0; r < P; ++r) {
                int coords[2] = {0, 0};
                MPI_Cart_coords(cart, r, 2, coords);
                ry_list[r] = coords[0];
                rx_list[r] = coords[1];
                split_axis(Nx + 1, Px, rx_list[r], nx_list[r], dx_list[r]);
                split_axis(Ny + 1, Py, ry_list[r], ny_list[r], dy_list[r]);
                counts[r] = nx_list[r] * ny_list[r];
                displs[r] = offset;
                offset += counts[r];
            }
            flat_recv.resize(offset);
        }

        MPI_Gatherv(u_owned.data(), nx_part * ny_part, MPI_DOUBLE,
                    flat_recv.data(), counts.data(), displs.data(), MPI_DOUBLE, 0, cart);

        if (rank == 0) {
            u_T.resize(static_cast<size_t>(Nx + 1) * (Ny + 1));
            for (int r = 0; r < P; ++r) {
                const double* src = &flat_recv[displs[r]];
                for (int i = 0; i < nx_list[r]; ++i) {
                    std::copy_n(&src[static_cast<size_t>(i) * ny_list[r]], ny_list[r],
                                &u_T[static_cast<size_t>(dx_list[r] + i) * (Ny + 1) + dy_list[r]]);
                }
            }
        }
    }

    double end_time = MPI_Wtime();

    for (int s = 0; s < 3; ++s) {
        for (MPI_Request& r : reqs[s]) MPI_Request_free(&r);
    }
    if (P > 1) MPI_Comm_free(&cart);

    if (rank == 0) {
        const double t_final = t0 + M * dt;
        const double sin_wt = std::sin(omega * t_final);
        double max_err = 0.0;
        for (int i = 0; i <= Nx; ++i) {
            const double sx = std::sin(kx * (xmin + i * dx));
            for (int j = 0; j <= Ny; ++j) {
                const double exact = sx * std::sin(ky * (ymin + j * dy)) * sin_wt;
                const double err = std::abs(u_T[static_cast<size_t>(i) * (Ny + 1) + j] - exact);
                if (err > max_err) max_err = err;
            }
        }

        const double duration1 = end_time - start_time1;
        const double duration2 = end_time - start_time2;

        if (!noheader) {
            std::cout << "Nx\t Ny\t M\t Procs\t Px\t Py\t B\t time_tot\t time_sol \t error\n";
        }
        std::cout << std::fixed << std::setprecision(6)
                  << Nx << "\t " << Ny << "\t " << M << "\t "
                  << P << "\t " << Px << "\t " << Py << "\t " << B << "\t "
                  << duration1 << "\t " << duration2 << "\t " << max_err << "\n";
    }

    MPI_Finalize();
    return 0;
}